import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const S = 1_000_000;
const H = 7200 * S, WARM = 600 * S, DEADLINE = 2 * S;
const WINDOW = [1800 * S, 2400 * S];
const rates = [4, 3, 2, 1];
const A = ['A', 8, 0, false], B = ['B', 8, 0, true];
const C = ['C', 6, 2, false], D = ['D', 6, 2, true];
const standard = [A, B, C, D];
const design = [
  ...[0.5, 1, 2, 4, 6].map(alpha => ({name: 'load_' + alpha, alpha})),
  {name: 'burst', burst: true}, {name: 'batch', batch: true},
  {name: 'split', configs: [['C71',7,1,false],['D71',7,1,true],C,D,['C53',5,3,false],['D53',5,3,true]]},
  {name: 'train_60', trainingMean: 60}, {name: 'train_240', trainingMean: 240},
  {name: 'accept_80', acceptance: 0.8}, {name: 'accept_100', acceptance: 1},
  {name: 'analytic', noTraining: true, configs: [A]}
];

function rng(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function duration(random, mean, cv) {
  const sigma2 = Math.log1p(cv * cv);
  const z = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  return Math.max(1, Math.round(S * mean * Math.exp(Math.sqrt(sigma2) * z - sigma2 / 2)));
}

// Event tuple: time, type, unique ID, tenant, duration or request object, validation draw.
const FINISH_I = 0, FINISH_T = 1, VALIDATE = 2, TIMEOUT = 3;
const ARRIVE_I = 4, ARRIVE_T = 5, READY = 6;
const before = (a,b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];

function traceFor(scenario, seed) {
  const {alpha = 1, burst, batch, trainingMean = 120, noTraining} = scenario;
  const trace = [];
  let id = 0;
  function poisson(j, start, end, rate, random) {
    for (let t = start;;) {
      t += Math.max(1, Math.round(-Math.log(1 - random()) * S / rate));
      if (t >= end) break;
      trace.push([t, ARRIVE_I, id++, j, duration(random, 0.2, 0.5), j]);
    }
  }
  for (let j = 0; j < rates.length; j++) {
    poisson(j, 0, H, rates[j] * alpha, rng(seed + 317 * j));
  }
  if (burst) poisson(0, ...WINDOW, 20 * alpha, rng(seed + 925731));
  if (!noTraining) {
    const training = rng(seed + 28001), extra = rng(seed + 38001);
    for (let j = 0; j < rates.length; j++) {
      for (let t = (900 + 225 * j) * S; t < H; t += 900 * S) {
        trace.push([t, ARRIVE_T, id++, j, duration(training, trainingMean, 0.3), training()]);
      }
      if (batch) trace.push([WINDOW[0], ARRIVE_T, id++, j, duration(extra, trainingMean, 0.3), extra()]);
    }
  }
  return trace.sort(before);
}

class Calendar {
  events = [];
  get first() { return this.events[0]; }

  add(event) {
    const items = this.events;
    let i = items.length;
    items.push(event);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (before(items[parent], event) <= 0) break;
      items[i] = items[parent];
      i = parent;
    }
    items[i] = event;
  }

  take() {
    const items = this.events;
    const event = items[0], last = items.pop();
    if (!items.length) return event;
    let i = 0;
    while (2 * i + 1 < items.length) {
      let child = 2 * i + 1;
      if (child + 1 < items.length && before(items[child + 1], items[child]) < 0) child++;
      if (before(items[child], last) >= 0) break;
      items[i] = items[child];
      i = child;
    }
    items[i] = last;
    return event;
  }
}

function counter() {
  return {input: 0, late: 0, overflow: 0, unauthorized: 0, stale: 0, delays: []};
}

function simulate(trace, config, acceptance = 0.95, withJournal = false) {
  const [, capI, capT, rr] = config;
  const states = rates.map(() => ({
    iq: new Map(), tq: [], active: false, stamp: 0, version: 0, main: counter(), window: counter()
  }));
  const schedule = new Calendar();
  const journal = [];
  const busy = [0, 0], queue = [0, 0], areaBusy = [0, 0], areaQueue = [0, 0], maxQueue = [0, 0];
  const training = {input: 0, rejected: 0, accepted: 0, overflow: 0, elapsed: 0};
  const turn = [0, 0];
  let now = 0, cursor = 0;
  const enqueue = (at, kind, id, tenant, data) => schedule.add([at, kind, id, tenant, data]);

  function log(kind, id, j, detail = '') {
    if (withJournal) journal.push([now / S, kind, id, j + 1, detail]);
  }

  function integrate(next) {
    const span = Math.max(0, Math.min(H, next) - Math.max(now, WARM));
    if (span) {
      for (let k = 0; k < 2; k++) {
        areaBusy[k] += busy[k] * span;
        areaQueue[k] += queue[k] * span;
        maxQueue[k] = Math.max(maxQueue[k], queue[k]);
      }
    }
  }

  function candidate(pool, j) {
    const state = states[j];
    const inference = pool !== 1 ? state.iq.values().next().value : undefined;
    const job = pool !== 0 || !capT ? (!state.active ? state.tq[0] : undefined) : undefined;
    if (!inference) return job;
    if (!job) return inference;
    return inference.ready < job.ready || (inference.ready === job.ready && inference.id < job.id) ? inference : job;
  }

  function dispatch(pool) {
    const isFull = () => !capT ? busy[0] + busy[1] >= capI :
      pool === 0 ? busy[0] >= capI : busy[1] >= capT;
    while (!isFull() && (pool === 0 ? queue[0] || (!capT && queue[1]) : queue[1])) {
      let chosen;
      for (let k = 0; k < states.length; k++) {
        const job = candidate(pool, (turn[pool] + k) % states.length);
        if (!job) continue;
        if (!chosen || job.ready < chosen.ready || (job.ready === chosen.ready && job.id < chosen.id)) chosen = job;
        if (rr) break;
      }
      if (!chosen) break;
      const {id, j, service} = chosen;
      const state = states[j];
      if (rr) turn[pool] = (j + 1) % states.length;
      if (chosen.train) {
        if (state.active || state.tq.shift() !== chosen) throw Error('Training lock');
        state.active = true;
        queue[1]--;
        busy[1]++;
        enqueue(now + service, FINISH_T, id, j, chosen);
        log('start_training', id, j);
      } else {
        if (!state.iq.delete(id)) throw Error('Missing inference');
        queue[0]--;
        busy[0]++;
        chosen.phase = 'running';
        chosen.stamp = state.stamp;
        chosen.version = state.version;
        enqueue(now + service, FINISH_I, id, j, chosen);
        log('start_inference', id, j, chosen.version);
      }
    }
  }

  function handle(event) {
    const [, type, id, j, data, extra] = event;
    const state = states[j];
    switch (type) {
      case ARRIVE_I: {
        const counts = now >= WARM ? [state.main] : [];
        if (now >= WINDOW[0] && now < WINDOW[1]) counts.push(state.window);
        for (const metrics of counts) metrics.input++;
        if (extra !== j) {
          for (const metrics of counts) metrics.unauthorized++;
          log('unauthorized', id, j);
          break;
        }
        const request = {id, j, service: data, ready: now + 40_000, arrival: now, phase: 'api', counts};
        enqueue(request.ready, READY, id, j, request);
        enqueue(now + DEADLINE, TIMEOUT, id, j, request);
        break;
      }
      case READY:
        if (data.phase !== 'api') break;
        if (state.iq.size >= 200) {
          for (const metrics of data.counts) metrics.overflow++;
          data.phase = 'done';
          log('inference_overflow', id, j);
        } else {
          state.iq.set(id, data);
          data.phase = 'waiting';
          queue[0]++;
        }
        break;
      case TIMEOUT:
        if (data.phase === 'done') break;
        if (data.phase === 'waiting') {
          if (!state.iq.delete(id)) throw Error('Missing expired inference');
          queue[0]--;
        }
        for (const metrics of data.counts) metrics.late++;
        log('timeout_' + data.phase, id, j);
        data.phase = 'done';
        break;
      case FINISH_I:
        busy[0]--;
        if (data.phase === 'running') {
          for (const metrics of data.counts) {
            metrics.delays.push((now - data.arrival) / S);
            if (now - data.stamp > 1800 * S) metrics.stale++;
          }
          data.phase = 'done';
          log('inference_ok', id, j, data.version);
        }
        break;
      case ARRIVE_T:
        training.input++;
        if (state.tq.length >= 2) {
          training.overflow++;
          log('training_overflow', id, j);
        } else {
          state.tq.push({id, j, ready: now, service: data, validation: extra, train: true});
          queue[1]++;
        }
        break;
      case FINISH_T:
        busy[1]--;
        enqueue(now + 10 * S, VALIDATE, id, j, data);
        break;
      case VALIDATE: {
        if (!state.active) throw Error('Missing active pipeline');
        state.active = false;
        const accepted = data.validation < acceptance;
        if (accepted) {
          state.stamp = data.ready;
          state.version++;
        }
        if (now <= H) {
          if (accepted) {
            training.accepted++;
            training.elapsed += (now - data.ready) / S;
          } else training.rejected++;
        }
        log(accepted ? 'published' : 'rejected', id, j, state.version);
        break;
      }
    }
  }

  function peek() {
    const ext = trace[cursor], internal = schedule.first;
    return !ext || (internal && before(internal, ext) < 0) ? internal : ext;
  }

  for (let first = peek(); first && first[0] <= H + DEADLINE; first = peek()) {
    integrate(first[0]);
    now = first[0];
    for (let event = first; event && event[0] === now; event = peek()) {
      if (event === trace[cursor]) cursor++;
      else schedule.take();
      handle(event);
    }
    dispatch(0);
    if (capT) dispatch(1);
    if (busy.some(n => n < 0) || queue.some(n => n < 0) ||
        (capT ? busy[0] > capI || busy[1] > capT : busy[0] + busy[1] > capI)) throw Error('Capacity');
  }
  integrate(H);

  function summarize({input, late, overflow, unauthorized, stale, delays}) {
    delays.sort((a,b) => a-b);
    const ok = delays.length;
    if (ok + late + overflow + unauthorized !== input) throw Error('Request conservation');
    return [input, ok, late, overflow, unauthorized, input ? ok / input : '',
      ok ? delays.reduce((a,b) => a+b, 0) / ok : '', ok ? delays[Math.ceil(0.95 * ok)-1] : '', ok ? stale / ok : ''];
  }

  const rows = states.flatMap((state, j) => [['all',j+1,...summarize(state.main)], ['window',j+1,...summarize(state.window)]]);
  const span = H - WARM;
  const unfinished = training.input - training.accepted - training.rejected - training.overflow;
  const resources = [areaBusy[0]/S,areaBusy[1]/S,(areaBusy[0]+areaBusy[1])/(8*span),areaBusy[0]/(capI*span),
    capT ? areaBusy[1]/(capT*span) : '',areaQueue[0]/span,areaQueue[1]/span,...maxQueue,
    training.input,training.accepted,training.rejected,training.overflow,unfinished,
    training.accepted ? training.elapsed/training.accepted : ''];
  return {rows, resources, journal};
}

function checks() {
  const entries = [
    [700*S,ARRIVE_I,0,0,1.96*S,0], [700*S,ARRIVE_I,1,1,3*S,1],
    [700*S,ARRIVE_I,2,2,S,1], [700*S,ARRIVE_I,8,2,S,2], [701*S,ARRIVE_I,3,3,0.2*S,3],
    [800*S,ARRIVE_T,4,0,S,0.99], [800*S,ARRIVE_T,5,0,S,0],
    [800*S,ARRIVE_T,6,0,S,0]
  ].sort(before);
  const {journal, resources} = simulate(entries,['check',2,1,false],0.95,true);
  const has = (kind,id,time) => journal.some(row => row[0]===time && row[1]===kind && row[2]===id);
  if (!has('inference_ok',0,702) || !has('timeout_running',1,702) ||
      !has('unauthorized',2,700) || !has('inference_ok',3,702.2) ||
      !has('timeout_waiting',8,702) || !has('rejected',4,811) ||
      !has('published',5,822) || !has('training_overflow',6,800) || resources[13] !== 0) throw Error('Control trace');
  const crowded = Array.from({length:202},(_,i) => [700*S,ARRIVE_I,i,0,200_000,0]);
  const overflow = simulate(crowded,A).rows[0];
  if (overflow[5] !== 2 || simulate([],A).resources[0] !== 0) throw Error('Queue limit or empty trace');
  const versionTrace = [[700*S,ARRIVE_T,0,0,S,0],[710*S,ARRIVE_I,1,0,1.5*S,0],[711*S,ARRIVE_I,2,0,0.2*S,0]];
  const versionLog = simulate(versionTrace,A,0.95,true).journal;
  if (versionLog.find(row=>row[1]==='inference_ok' && row[2]===1)?.[4] !== 0 ||
      versionLog.find(row=>row[1]==='inference_ok' && row[2]===2)?.[4] !== 1) throw Error('Version snapshot');
  const oneTenant = entries.filter(event=>event[3]===0);
  if (JSON.stringify(simulate(oneTenant,A)) !== JSON.stringify(simulate(oneTenant,B))) throw Error('Single-tenant FIFO/RR');
  if (JSON.stringify(simulate(entries,A)) !== JSON.stringify(simulate(entries,A))) throw Error('Replay');
  return journal;
}

const journal = checks();
if (process.argv.includes('--check')) {
  console.log('Control checks passed.');
} else {
  const output = fileURLToPath(new URL('../Результаты/', import.meta.url));
  fs.mkdirSync(output, {recursive:true});
  const repeats = 30;
  const requests = [['scenario','rep','seed','config','period','tenant','input','ok','timeout','overflow','unauthorized','p_ok','mean_s','p95_s','stale_share']];
  const resources = [['scenario','rep','seed','config','slot_seconds_i','slot_seconds_t','util_total','util_i_or_i_share','util_t_dedicated',
    'mean_q_i','mean_q_t','max_q_i','max_q_t','train_input','train_ok','train_rejected','train_overflow','train_unfinished','train_mean_s']];
  for (const scenario of design) {
    for (let i=1; i<=repeats; i++) {
      const seed = 221206 + 104729 * i;
      const trace = traceFor(scenario, seed);
      for (const config of scenario.configs ?? standard) {
        const result = simulate(trace, config, scenario.acceptance);
        const prefix = [scenario.name,i,seed,config[0]];
        requests.push(...result.rows.map(row=>[...prefix,...row]));
        resources.push([...prefix,...result.resources]);
      }
    }
    console.log(scenario.name);
  }
  for (const [name, data] of Object.entries({requests,resources,control:[['time_s','event','id','tenant','detail'],...journal]})) {
    fs.writeFileSync(output+'/'+name+'.csv',data.map(row=>row.join(',')).join('\n')+'\n');
  }
  console.log(resources.length - 1 + ' completed simulations');
}

