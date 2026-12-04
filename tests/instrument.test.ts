import assert from 'node:assert/strict';
import {test} from 'node:test';
import {Mesh} from '../src/grid/mesh.js';
import {scenario} from '../src/forecast/input.js';
import {forecast} from '../src/forecast/run.js';
import {instrumentedSample} from '../src/forecast/sample.js';
import {InstrumentTimeline,readInstrumentKinds} from '../src/sensors/instrument.js';
import type {InstrumentKind} from '../src/sensors/instrument.js';
import {fitInstrumented,calibrateInstrument,recomputeInstrumentStates} from '../src/fit/instrumentFit.js';
import {decompose,feasibleRange} from '../src/fit/solve.js';
import {close} from './support.js';

const kind:InstrumentKind={key:'K',usableLow:-30,usableHigh:45,capacity:100,
  iceRate:.5,thawRate:.2,boundary:.02,thresholdBand:.25};
const mesh=new Mesh([0,1],[0,1]);
const D=(v:number)=>Float64Array.of(0,0,v);
const station=(reports:unknown[],initialIce=0)=>({
  key:'S',region:{x0:0,y0:0,x1:1,y1:1},start:0,end:4,
  phases:Float64Array.of(0,0,1),value:null,sigma:1,minimum:.1,
  instrument:{kind:'K',initialIce,reports,calibration:[]},
});

function timeline(reports:unknown[],deposits:number[],surfaces:number[],initialIce=0) {
  const s=station(reports as never,initialIce);
  const tl=new InstrumentTimeline(mesh,s as never,kind,100,initialIce);
  for(let t=0;t<4;t++) tl.advance(t,D(deposits[t]),Float64Array.of(surfaces[t]));
  return {tl,reading:tl.compare(1)};
}

test('覆冰在冻雨段累积、回暖段按比例恢复，缺报不清零',()=>{
  const reports=[{start:0,end:4,status:'normal',value:0,sigma:1}];
  const {tl,reading}=timeline(reports,[1,1,1,1],[-5,-5,5,5]);
  const tr=tl.trace;
  assert.equal(tr[0].branch,'cold');
  assert.equal(tr[2].branch,'thaw');
  assert.ok(tr[3].blockageAfter<tr[2].blockageBefore);
  // 第二个窗口落在缺报上，但覆冰状态延续而非归零。
  const miss=station([
    {start:0,end:2,status:'normal',value:0,sigma:1},
    {start:2,end:4,status:'missing',value:null,sigma:null},
  ]);
  const tl2=new InstrumentTimeline(mesh,miss as never,kind,100);
  for(let t=0;t<4;t++) tl2.advance(t,D(1),Float64Array.of(-5));
  const r2=tl2.compare(1);
  assert.equal(r2.reports![1].outcome,'missing');
  assert.ok(r2.ice!.final>0);
  assert.equal(r2.reports![1].evidence,false);
});

test('量筒饱和只给下限，越界温度窗口完全没有有效读数',()=>{
  const small={...kind,capacity:.3};
  const s=station([{start:0,end:4,status:'lower',value:.3,sigma:1}]);
  const tl=new InstrumentTimeline(mesh,s as never,small,100);
  for(let t=0;t<4;t++) tl.advance(t,D(1),Float64Array.of(-5));
  const r=tl.compare(1);
  assert.equal(r.reports![0].outcome,'lower');
  assert.equal(r.reports![0].boundActive,true);
  // 高温越界（usableHigh=45 不触发），改用低温越界的型式。
  const restricted={...kind,usableLow:0,usableHigh:45};
  const tl2=new InstrumentTimeline(mesh,s as never,restricted,100);
  for(let t=0;t<4;t++) tl2.advance(t,D(1),Float64Array.of(-5));
  const r2=tl2.compare(1);
  assert.equal(r2.reports![0].outcome,'unavailable');
  assert.equal(r2.reports![0].predicted,null);
  assert.equal(r2.ice!.unusableSteps,4);
});

test('同一仪器状态跨窗口按观测时间共享，只在新观测处增加证据',()=>{
  const s=station([
    {start:0,end:2,status:'normal',value:0,sigma:1},
    {start:2,end:4,status:'normal',value:0,sigma:1},
  ]);
  const tl=new InstrumentTimeline(mesh,s as never,kind,100);
  for(let t=0;t<4;t++) tl.advance(t,D(1),Float64Array.of(-5));
  // 第二窗起点的覆冰等于第一窗结束状态，而非重新从 0 开始。
  assert.equal(tl.windows[1].blockageBefore,tl.windows[0].blockageAfter);
  assert.ok(tl.windows[1].blockageBefore>0);
});

test('仪器伴随的沉积与温度梯度与中心差分一致，近界处标注梯度失效',()=>{
  const reports=[{start:0,end:4,status:'normal',value:0,sigma:1}];
  const lossAt=(dep:number[],temp:number[])=>
    InstrumentTimeline.loss(timeline(reports,dep,temp).reading.reports!);
  const base=timeline(reports,[1,1,1,1],[-1.5,-1.5,-1.5,-1.5]);
  const adj=base.tl.pullback(base.reading.reports!,undefined,0,4);
  const eps=1e-7;
  for(let k=0;k<4;k++) {
    const up=[1,1,1,1].map((v,i)=>i===k?v+eps:v);
    const dn=[1,1,1,1].map((v,i)=>i===k?v-eps:v);
    const fd=(lossAt(up,[-1.5,-1.5,-1.5,-1.5])-lossAt(dn,[-1.5,-1.5,-1.5,-1.5]))/(2*eps);
    close(adj.depositAdj[k][2],fd,1e-6);
  }
  const baseT=[-1.5,-1.5,-1.5,-1.5];
  const tUp=baseT.map(v=>v+eps), tDn=baseT.map(v=>v-eps);
  const fdT=(lossAt([1,1,1,1],tUp)-lossAt([1,1,1,1],tDn))/(2*eps);
  // 单格整段同温的差分等于该格各步表面温度伴随之和。
  const surfaceSum=adj.surfaceAdjByStep.reduce((a,row)=>a+row[0],0);
  close(surfaceSum,fdT,1e-6);
  assert.equal(adj.temperatureUseful,true);
  // 深冷折点外 c(T) 为常数，温度梯度严格为零，并标记为不可用。
  const deep=timeline(reports,[1,1,1,1],[-20,-20,-20,-20]);
  const deepAdj=deep.tl.pullback(deep.reading.reports!,undefined,0,4);
  assert.equal(deepAdj.surfaceAdjByStep.reduce((a,row)=>a+row[0],0),0);
  assert.equal(deepAdj.temperatureUseful,false);
  const deepEps=1e-7;
  const deepFd=(lossAt([1,1,1,1],[-20,-20,-20,-20+deepEps])
    -lossAt([1,1,1,1],[-20,-20,-20,-20-deepEps]))/(2*deepEps);
  close(deepFd,0,1e-6);
});

test('下界观测只在模型低于下限时产生单向损失，饱和点子梯度为零',()=>{
  const small={...kind,capacity:.5};
  const s=station([{start:0,end:4,status:'lower',value:.5,sigma:1}]);
  const tl=new InstrumentTimeline(mesh,s as never,small,100);
  for(let t=0;t<4;t++) tl.advance(t,D(.3),Float64Array.of(20));
  const r=tl.compare(1);
  // 模型筒量 1.2 超过下限 .5，残差取子梯度 0。
  assert.equal(r.reports![0].residual,0);
  const low=new InstrumentTimeline(mesh,s as never,{...small,capacity:10},100);
  for(let t=0;t<4;t++) low.advance(t,D(.05),Float64Array.of(20));
  const r2=low.compare(1);
  assert.ok((r2.reports![0].residual??1)<0);
});

test('端到端：覆冰场景的前向、伴随与普通站点入口同时可用',()=>{
  const t=scenario(instrumentedSample());
  assert.ok(t.instruments.length>=2);
  const run=forecast(t);
  const iced=run.match.readings.filter(r=>r.instrument);
  assert.ok(iced.length>=2);
  assert.ok(run.match.readings.some(r=>!r.instrument && r.state==='scored'));
  assert.ok(run.match.readings.flatMap(r=>r.reports??[]).some(r=>r.outcome==='missing'));
  assert.ok(run.match.readings.flatMap(r=>r.reports??[]).some(r=>r.outcome==='lower'));
  const grad=forecast({...t,options:{...t.options,gradient:true}});
  assert.ok(grad.gradients&&grad.instrumentGradients);
  // 覆冰温度通道伴随与对单个格点地面温度的中心差分一致。
  const eps=1e-6;
  const targetCell=0, stepIndex=2;
  const perturb=(delta:number)=>scenario({...instrumentedSample(),
    steps:instrumentedSample().steps.map((f,i)=>i===stepIndex?
      {...f,surface:f.surface.map((v:number,j:number)=>j===targetCell?v+delta:v)}:f)});
  const lossAt=(d:number)=>forecast(perturb(d)).match.loss;
  const fd=(lossAt(eps)-lossAt(-eps))/(2*eps);
  close(grad.gradients!.steps[stepIndex].surface[targetCell],fd,1e-5);
  // 普通（无仪器）场景的读数口径保持不变。
  const sample=instrumentedSample();
  const {instruments,...rest}=sample;
  const plain=forecast(scenario({...rest,stations:
    sample.stations.map((s:any)=>{const {instrument,...row}=s;return row;})}));
  assert.equal(plain.instrumentGradients,undefined);
  assert.ok(plain.match.scored>=1);
});

test('联合拟合区分可辨参数与零空间方向，正则不会把范围报成点值',()=>{
  const t=scenario(instrumentedSample());
  const fit=fitInstrumented(t,{rounds:4,ridge:.01,damping:.05});
  assert.ok(fit.parameters.length===3+2*t.instruments.length);
  for(const p of fit.parameters) {
    if(!p.identified) {
      assert.ok(p.lower!==null&&p.upper!==null);
      assert.match(p.evidence,/零空间/);
    } else {
      assert.equal(p.lower,null);
    }
  }
  // 列主元分解在单位矩阵上满秩、在全同列上秩 1。
  assert.equal(decompose([[1,0],[0,1]]).rank,2);
  assert.equal(decompose([[1,1],[1,1]]).rank,1);
  const range=feasibleRange([0,0],[1,1],[1,1]);
  assert.ok(range.lower>=-1&&range.upper<=1);
});

test('独立校准记录拟合同型式参数，且可从原资料重算受影响状态',()=>{
  const t=scenario(instrumentedSample());
  const owner=t.stations.find(s=>s.instrument?.calibration.length)!;
  const kindRow=t.instruments.find(k=>k.key===owner.instrument!.kind)!;
  const calibrated=calibrateInstrument(t,kindRow,6);
  assert.ok(calibrated.records>=1);
  assert.ok(Number.isFinite(calibrated.iceRate)&&Number.isFinite(calibrated.thawRate));
  const states=recomputeInstrumentStates(t);
  assert.deepEqual(states.map(s=>s.key).sort(),
    t.stations.filter(s=>s.instrument).map(s=>s.key).sort());
  const one=states.find(s=>s.key===owner.key)!;
  assert.equal(one.trace.length,t.steps.length);
  assert.ok(one.ice!.maximum>=one.ice!.initial);
});

test('仪器型式与报告输入校验拒绝未知型式、乱序窗口和非法状态',()=>{
  assert.throws(()=>readInstrumentKinds([{key:'X',usableLow:10,usableHigh:0,
    capacity:1,iceRate:1,thawRate:.1}]),/温度区间/);
  const bad=instrumentedSample();
  const badStations=bad.stations as any[];
  const iced=badStations.find(s=>s.instrument)!;
  iced.instrument.reports=iced.instrument.reports.map((r:any,i:number)=>
    i===0?{...r,status:'weird'}:r);
  assert.throws(()=>scenario(bad),/观测形态/);
  const unknown=instrumentedSample();
  const unknownStations=unknown.stations as any[];
  unknownStations.find(s=>s.instrument)!.instrument.kind='未登记';
  assert.throws(()=>scenario(unknown),/未登记/);
  // 报告窗口必须按观测顺序、互不重叠：把多窗站点的顺序颠倒应被拒绝。
  const overlap=instrumentedSample();
  const overlapStations=overlap.stations as any[];
  const target=overlapStations.find(s=>s.instrument && s.instrument.reports.length>1)!;
  target.instrument.reports=[...target.instrument.reports].reverse();
  assert.throws(()=>scenario(overlap),/重复|顺序/);
});
