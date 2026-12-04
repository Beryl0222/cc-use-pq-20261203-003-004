/**
 * 覆冰仪器的独立校准、联合拟合与可辨识性报告。
 *
 * 暖层偏差（控制参数）和仪器反应（覆冰参数）在短观测里可能产生相似的峰值，
 * 这里把两类参数放进同一个目标，但用信息矩阵的列主元分解区分：
 *  - 主元方向上的参数由已到观测可辨识，给出点值；
 *  - 零空间方向只能沿可行箱约束确定取值范围，正则选出的数不会被当成测定值。
 */
import { need, total } from '../grid/mesh.js';
import type { Scenario } from '../forecast/input.js';
import { forecast, type Forecast } from '../forecast/run.js';
import type { Controls } from '../physics/phase.js';
import type { InstrumentKind } from '../sensors/instrument.js';
import { InstrumentTimeline } from '../sensors/instrument.js';
import type { CalibrationInput, ReportResult, Station } from '../sensors/footprint.js';
import { decompose, feasibleRange } from './solve.js';

export interface RateTriple {iceRate:number; thawRate:number}
export interface CalibratedKind extends RateTriple {
  kind:string; loss:number; records:number; evidence:number; status:string;
}

/** 用一份独立校准记录驱动同一台仪器的时间线，记录与业务观测互不污染。 */
function replayCalibration(deposited:Float64Array,task:Scenario,station:Station,kind:InstrumentKind,
  record:CalibrationInput,overrides:RateTriple) {
  const calibrated:InstrumentKind={...kind,iceRate:overrides.iceRate,thawRate:overrides.thawRate};
  const calibrationStation:Station={...station,start:0,end:task.steps.length,
    instrument:{kind:kind.key,initialIce:record.initialIce,
      reports:record.observations,calibration:[]}};
  const timeline=new InstrumentTimeline(task.mesh,calibrationStation,calibrated,
    Math.floor(task.options.memory/24),record.initialIce);
  for(let t=0;t<task.steps.length;t++) {
    timeline.advance(t,deposited,task.steps[t].air.surface);
  }
  return timeline.compare(timeline.map.coverage);
}

function calibrationLoss(deposited:Float64Array,task:Scenario,station:Station,kind:InstrumentKind,
  record:CalibrationInput,rates:RateTriple) {
  const reading=replayCalibration(deposited,task,station,kind,record,rates);
  return {loss:InstrumentTimeline.loss(reading.reports!),
    evidence:reading.reports!.filter(r=>r.evidence).length,
    reports:reading.reports!};
}

/** 对一种仪器型式，汇总所有站点提供的独立校准记录并拟合两个反应参数。 */
export function calibrateInstrument(task:Scenario,kind:InstrumentKind,
  rounds=18):CalibratedKind {
  const owners=task.stations.filter(s=>s.instrument?.kind===kind.key);
  const records=owners.flatMap(s=>s.instrument!.calibration.map(c=>({station:s,record:c})));
  need(records.length>0,'仪器型式 '+kind.key+' 没有独立校准记录');
  // 仪器反应参数不改变物理沉积，整段沉积只需模拟一次。
  const deposited=forecast({...task,options:{...task.options,gradient:false}}).deposited;
  const point:RateTriple={iceRate:kind.iceRate,thawRate:kind.thawRate};
  const bounds:RateTriple={iceRate:100,thawRate:1};
  const evaluate=(rates:RateTriple)=>records.reduce((acc,{station,record})=>{
    const part=calibrationLoss(deposited,task,station,kind,record,rates);
    return {loss:acc.loss+part.loss,evidence:acc.evidence+part.evidence};
  },{loss:0,evidence:0});
  let previous=evaluate(point);
  let status='round-limit';
  for(let round=0;round<rounds;round++) {
    const step:RateTriple={iceRate:0,thawRate:0};
    for(const key of ['iceRate','thawRate'] as const) {
      const h=Math.max(1e-4,point[key]*1e-5);
      const plus={...point,[key]:Math.min(bounds[key],point[key]+h)} as RateTriple;
      const minus={...point,[key]:Math.max(0,point[key]-h)} as RateTriple;
      const width=plus[key]-minus[key];
      if(width<=0) continue;
      const slope=(evaluate(plus).loss-evaluate(minus).loss)/width;
      step[key]=slope;
    }
    let factor=1, accepted=false;
    for(let trial=0;trial<14;trial++,factor*=.5) {
      const candidate:RateTriple={
        iceRate:Math.max(0,Math.min(bounds.iceRate,point.iceRate-factor*step.iceRate)),
        thawRate:Math.max(0,Math.min(bounds.thawRate,point.thawRate-factor*step.thawRate))};
      const next=evaluate(candidate);
      if(next.loss<previous.loss-1e-12) {
        Object.assign(point,candidate); previous=next; accepted=true; break;
      }
    }
    if(!accepted) {status='step-limited';break;}
    if(total(Object.values(step).map(v=>v*v))<1e-14) {status='converged';break;}
  }
  return {kind:kind.key,...point,loss:previous.loss,records:records.length,
    evidence:previous.evidence,status};
}

export interface ParameterInfo {
  name:string; value:number; identified:boolean;
  lower:number|null; upper:number|null; rangeApproximate:boolean;
  evidence:string;
}
export interface InstrumentedFit {
  controls:Controls; rates:Record<string,RateTriple>; loss:number; status:string;
  informationRank:number; parameters:ParameterInfo[];
  saturatedEvidence:string[]; thresholdEvidence:string[];
}

interface ParameterSlot {name:string; kind:'control'|'rate'; key:string; bound:number}

function slotsFor(task:Scenario,kinds:InstrumentKind[]) {
  const slots:ParameterSlot[]=[
    {name:'warm',kind:'control',key:'warm',bound:30},
    {name:'freeze',kind:'control',key:'freeze',bound:30},
    {name:'moisture',kind:'control',key:'moisture',bound:15},
  ];
  for(const kind of kinds) {
    slots.push({name:kind.key+'.iceRate',kind:'rate',key:kind.key+':iceRate',bound:100});
    slots.push({name:kind.key+'.thawRate',kind:'rate',key:kind.key+':thawRate',bound:1});
  }
  return slots;
}

function applyPoint(task:Scenario,point:number[],slots:ParameterSlot[],kinds:InstrumentKind[]) {
  const controls:Controls={warm:point[0],freeze:point[1],moisture:point[2]};
  const rateByKind=new Map<string,RateTriple>();
  for(const kind of kinds) rateByKind.set(kind.key,{iceRate:kind.iceRate,thawRate:kind.thawRate});
  slots.forEach((slot,i)=>{
    if(slot.kind!=='rate') return;
    const [key,field]=slot.key.split(':');
    const rates=rateByKind.get(key)!;
    rates[field as keyof RateTriple]=point[i];
  });
  const instruments=kinds.map(k=>({...k,...rateByKind.get(k.key)!}));
  const scenario:Scenario={...task,controls,instruments};
  return {scenario,instruments};
}

function pointFrom(task:Scenario,kinds:InstrumentKind[],slots:ParameterSlot[]) {
  const point=[task.controls.warm,task.controls.freeze,task.controls.moisture];
  for(const kind of kinds) point.push(kind.iceRate,kind.thawRate);
  return point;
}

function totalLoss(run:Forecast) {
  return run.match.loss;
}

/** 联合拟合控制参数与各型式仪器反应参数，并给出可辨识性结论。 */
export function fitInstrumented(task:Scenario,api:{rounds:number;ridge:number;damping:number},
  calibrated:Record<string,RateTriple>={}):InstrumentedFit {
  const kinds=task.instruments.map(k=>({...k,...(calibrated[k.key]??{})}));
  const slots=slotsFor(task,kinds);
  const n=slots.length;
  let point=pointFrom(task,kinds,slots);
  const bounds=slots.map(s=>s.bound);
  const evaluate=(candidate:number[])=>{
    const {scenario}=applyPoint(task,candidate,slots,kinds);
    return forecast({...scenario,options:{...scenario.options,gradient:false}});
  };
  const penalty=(candidate:number[])=>.5*api.ridge*total(candidate.map((v,i)=>v*v));
  let run=evaluate(point);
  let previous=totalLoss(run)+penalty(point);
  let status='round-limit';
  for(let round=0;round<api.rounds;round++) {
    // 中心差分梯度：同时覆盖控制参数与覆冰参数，避免把相似峰值误判为同一方向。
    const gradient:number[]=[];
    for(let i=0;i<n;i++) {
      const h=Math.max(1e-4,Math.abs(point[i])*1e-5);
      const plus=point.map((v,j)=>j===i?Math.min(bounds[i],v+h):v);
      const minus=point.map((v,j)=>j===i?Math.max(-bounds[i],v-h):v);
      const width=plus[i]-minus[i];
      gradient.push(width>0?(totalLoss(evaluate(plus))-totalLoss(evaluate(minus)))/width:0);
    }
    // 差分梯度外积给出信息矩阵；秩由列主元分解另行判定。
    const gram=Array.from({length:n},(_,i)=>
      Array.from({length:n},(_,j)=>gradient[i]*gradient[j]));
    const slope=gradient.map((g,i)=>g+api.ridge*point[i]);
    const change=solveDense(gram,slope,api.damping+api.ridge,bounds,point);
    const norm=Math.sqrt(total(change.map(v=>v*v)));
    if(norm<1e-8) {status='converged';break;}
    let factor=1, accepted=false;
    for(let trial=0;trial<16;trial++,factor*=.5) {
      const candidate=point.map((v,i)=>Math.max(-bounds[i],Math.min(bounds[i],v-factor*change[i])));
      const next=evaluate(candidate);
      const cost=totalLoss(next)+penalty(candidate);
      const descent=total(slope.map((s,i)=>s*(point[i]-candidate[i])));
      if(descent>0 && cost<=previous-1e-4*descent) {
        point=candidate; run=next; previous=cost; accepted=true; break;
      }
    }
    if(!accepted) {status='step-limited';break;}
  }
  const finalRun=run;
  // 用每个证据报告对每个参数的差分构造信息矩阵，再做列主元分解。
  const information=informationMatrix(task,kinds,slots,point);
  const decomposition=decompose(information);
  const parameters:ParameterInfo[]=slots.map((slot,i)=>{
    const identified=decomposition.pivots.includes(i);
    if(identified) return {name:slot.name,value:point[i],identified:true,
      lower:null,upper:null,rangeApproximate:false,
      evidence:'信息矩阵主元方向，已到观测可辨'};
    const direction=decomposition.nullSpace.find(v=>Math.abs(v[i])>1e-9)??new Array(n).fill(0);
    const range=feasibleRange(point,direction,bounds);
    return {name:slot.name,value:point[i],identified:false,
      lower:point[i]+range.lower*direction[i],upper:point[i]+range.upper*direction[i],
      rangeApproximate:!range.exact,
      evidence:'零空间方向，正则只给出落点，观测仅约束取值范围'};
  });
  const reports=finalRun.match.readings.flatMap(r=>r.reports??[]);
  return {
    controls:{warm:point[0],freeze:point[1],moisture:point[2]},
    rates:Object.fromEntries(kinds.map(k=>[k.key,{iceRate:point[slots.findIndex(s=>s.key===k.key+':iceRate')],
      thawRate:point[slots.findIndex(s=>s.key===k.key+':thawRate')]}])),
    loss:previous,status,informationRank:decomposition.rank,parameters,
    saturatedEvidence:reports.filter(r=>r.boundActive||r.iceSaturated).map(r=>`${r.start}-${r.end}`),
    thresholdEvidence:reports.filter(r=>r.nearThreshold).map(r=>`${r.start}-${r.end}`),
  };
}

function informationMatrix(task:Scenario,kinds:InstrumentKind[],slots:ParameterSlot[],point:number[]) {
  const n=slots.length;
  // 以总损失的差分梯度外积作为秩揭示矩阵；零空间即梯度照不到的参数组合。
  const gradient:number[]=[];
  for(let i=0;i<n;i++) {
    const h=Math.max(1e-4,Math.abs(point[i])*1e-5);
    const plus=point.map((v,j)=>j===i?Math.min(slots[i].bound,v+h):v);
    const minus=point.map((v,j)=>j===i?Math.max(-slots[i].bound,v-h):v);
    const width=plus[i]-minus[i];
    const lossAt=(candidate:number[])=>totalLoss(evaluateFixed(task,kinds,slots,candidate));
    gradient.push(width>0?(lossAt(plus)-lossAt(minus))/width:0);
  }
  return Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>gradient[i]*gradient[j]));
}

function evaluateFixed(task:Scenario,kinds:InstrumentKind[],slots:ParameterSlot[],candidate:number[]) {
  return forecast({...applyPoint(task,candidate,slots,kinds).scenario,
    options:{...task.options,gradient:false}});
}

function solveDense(matrix:number[][],rhs:number[],damping:number,
  bounds:number[],point:number[]) {
  const n=rhs.length;
  const a=matrix.map((row,i)=>row.map((v,j)=>v+(i===j?damping:0)));
  const b=[...rhs];
  const order=[...a.keys()];
  for(let k=0;k<n;k++) {
    let pivot=k;
    for(let i=k+1;i<n;i++) if(Math.abs(a[i][k])>Math.abs(a[pivot][k])) pivot=i;
    [a[k],a[pivot]]=[a[pivot],a[k]]; [b[k],b[pivot]]=[b[pivot],b[k]];
    [order[k],order[pivot]]=[order[pivot],order[k]];
    if(Math.abs(a[k][k])<1e-14) a[k][k]=1e-14;
    for(let i=k+1;i<n;i++) {
      const ratio=a[i][k]/a[k][k];
      for(let j=k;j<n;j++) a[i][j]-=ratio*a[k][j];
      b[i]-=ratio*b[k];
    }
  }
  const x=new Array(n).fill(0);
  for(let i=n-1;i>=0;i--) {
    let sum=b[i];
    for(let j=i+1;j<n;j++) sum-=a[i][j]*x[j];
    x[i]=sum/a[i][i];
  }
  const restored=new Array(n).fill(0);
  order.forEach((original,i)=>restored[original]=x[i]);
  // 限制单步不要越过箱约束。
  return restored.map((v,i)=>Math.max(-bounds[i]-point[i],Math.min(bounds[i]-point[i],v)));
}

/** 从原观测和校准资料重算每个覆冰站点的完整仪器状态轨迹。 */
export function recomputeInstrumentStates(task:Scenario,
  rateOverride:Record<string,RateTriple>={}) {
  const kinds=new Map(task.instruments.map(k=>
    [k.key,{...k,...(rateOverride[k.key]??{})}]));
  const run=forecast({...task,options:{...task.options,gradient:false}});
  return task.stations.flatMap(station=>{
    if(!station.instrument) return [];
    const kind=kinds.get(station.instrument.kind)!;
    const timeline=new InstrumentTimeline(task.mesh,station,kind,
      Math.floor(task.options.memory/24));
    for(let t=0;t<task.steps.length;t++) {
      timeline.advance(t,run.deposited,task.steps[t].air.surface);
    }
    const reading=timeline.compare(timeline.map.coverage);
    return [{key:station.key,kind:kind.key,ice:reading.ice,
      reports:reading.reports as ReportResult[],trace:timeline.trace.map(row=>({...row}))}];
  });
}
