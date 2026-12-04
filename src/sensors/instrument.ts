/**
 * 覆冰仪器状态机：模拟冻雨覆冰、回暖恢复、量筒饱和与缺报。
 *
 * 同一台仪器在多个时间窗之间共享一份连续状态：
 *  - 覆冰量 b∈[0,1] 只随连续的时间步演变，短暂缺报不会把它清零；
 *  - 每个报告窗口只累计该窗内按当前有效灵敏度采到的量，窗间量筒归零；
 *  - 采到的量达到容量上限后，读数只能作为真实沉积的下限；
 *  - 温度离开仪器可用区间的窗口没有有效读数。
 */
import { list, need, number, object, area, type Mesh } from '../grid/mesh.js';
import { PHASES } from '../grid/transport.js';
import { Observer, footprint, type Footprint, type Station,
  type Reading, type ReportResult, type ReportStatus, type IceSummary, type Match } from './footprint.js';

export interface InstrumentKind {
  key:string;
  /** 可用温度区间（摄氏度）：区间外仪器读数无效。 */
  usableLow:number; usableHigh:number;
  /** 量筒容量，累计采到该量后读数仅为下限。 */
  capacity:number;
  /** 冻雨覆冰速率（对单位冰相暴露量）。 */
  iceRate:number;
  /** 回暖时覆冰脱落速率（每步相对比例）。 */
  thawRate:number;
  /** 覆冰饱和判定的近界距离，用于说明梯度何时失效。 */
  boundary:number;
  /** 回暖阈值的滞后半宽。 */
  thresholdBand:number;
}

export function readInstrumentKinds(raw:unknown):InstrumentKind[] {
  const seen=new Set<string>();
  return list(raw,'仪器型式',1,64,(entry)=>{
    const d=object(entry,['key','usableLow','usableHigh','capacity','iceRate','thawRate'],
      ['boundary','thresholdBand']);
    const key=String(d.key);
    need(/^[\p{L}\p{N}_-]{1,60}$/u.test(key),'仪器型式编号无效');
    need(!seen.has(key),'仪器型式编号重复 '+key);
    seen.add(key);
    const usableLow=number(d.usableLow,'可用温度下限',-80,70);
    const usableHigh=number(d.usableHigh,'可用温度上限',-80,70);
    need(usableHigh>usableLow,'仪器可用温度区间无效');
    return {key,usableLow,usableHigh,
      capacity:number(d.capacity,'量筒容量',1e-9,1e12),
      iceRate:number(d.iceRate,'覆冰速率',0,100),
      thawRate:number(d.thawRate,'回暖脱落速率',0,1),
      boundary:number(d.boundary??0.02,'覆冰近界距离',1e-6,0.2),
      thresholdBand:number(d.thresholdBand??0.25,'回暖滞后半宽',1e-4,5)};
  });
}

/** 单个时间步上、单个站点的连续仪器状态。 */
export interface StepTrace {
  step:number; usable:boolean; temperature:number;
  blockageBefore:number; blockageAfter:number; exposure:number;
  caught:number; sensitivity:number; arriving:number;
  branch:'cold'|'thaw'|'idle'; nearThreshold:boolean; saturated:boolean;
}

/** 报告窗结束时保留的全部证据。 */
interface WindowTrace {
  start:number; end:number; predicted:number; usableSteps:number;
  boundActive:boolean; saturated:boolean; nearThreshold:boolean;
  blockageBefore:number; blockageAfter:number;
}

const clamp01=(x:number)=>Math.max(0,Math.min(1,x));

/** 纯函数式的单站时间线，便于从原观测和校准资料独立重算。 */
export class InstrumentTimeline {
  readonly map:Footprint;
  readonly trace:StepTrace[]=[];
  private readonly traceAt=new Map<number,StepTrace>();
  readonly windows:WindowTrace[]=[];
  private blockage:number;
  private gauge=0;
  private windowIndex=0;
  private boundActive=false;
  private saturated=false;
  private nearThreshold=false;
  private windowBlockageBefore=0;
  private usableSteps=0;

  constructor(readonly mesh:Mesh,readonly station:Station,readonly kind:InstrumentKind,
    maxTerms:number,initialIce?:number) {
    this.map=footprint(mesh,station.region,maxTerms);
    this.blockage=clamp01(initialIce??station.instrument!.initialIce);
    // Tbar=Σ_j (A_j/A_region) T_j：footprint 系数是覆盖率（A_j/格面积），乘回格面积得 A_j。
    this.temperatureWeights=Array.from(this.map.ids,(n,j)=>{
      const intersection=this.map.coefficients[j]*area(mesh.at(n));
      return intersection/this.regionArea;
    });
  }
  private readonly temperatureWeights:number[];
  private get regionArea() {return area(this.station.region);}

  private temperature(surface:Float64Array) {
    let sum=0;
    for(let j=0;j<this.map.ids.length;j++) {
      sum+=surface[this.map.ids[j]]*this.temperatureWeights[j];
    }
    return sum;
  }

  /** 前向推进一个物理步；沉积场按相态、每格三个值排列。 */
  advance(step:number,deposited:Float64Array,surface:Float64Array):StepTrace {
    const s=this.station;
    const blockageBefore=this.blockage;
    const temperature=this.temperature(surface);
    const usable=temperature>=this.kind.usableLow && temperature<=this.kind.usableHigh;
    let exposure=0, arriving=0;
    for(let j=0;j<this.map.ids.length;j++) {
      const offset=PHASES*this.map.ids[j], w=this.map.coefficients[j];
      let local=0;
      for(let p=0;p<PHASES;p++) local+=deposited[offset+p]*s.phases[p];
      const amount=local*w;
      arriving+=amount;
      exposure+=amount*s.phases[2];
    }
    const sensitivity=1-blockageBefore;
    const caught=arriving*sensitivity;
    let branch:StepTrace['branch']='idle';
    let blockageAfter=blockageBefore;
    const band=this.kind.thresholdBand;
    const nearThreshold=Math.abs(temperature)<=band;
    if(temperature< -band) {
      branch='cold';
      // b' = b + r·e·(1-b)·c(T)；(1-b) 是状态自限项，clamp01 再处理数值越界。
      const coldFactor=Math.min(1,Math.max(0,(-band-temperature)/2));
      blockageAfter=clamp01(blockageBefore+this.kind.iceRate*exposure*(1-blockageBefore)*coldFactor);
    } else if(temperature>band) {
      branch='thaw';
      blockageAfter=clamp01(blockageBefore*(1-this.kind.thawRate));
    }
    const saturated=blockageAfter>=1-this.kind.boundary;
    const row:StepTrace={step,usable,temperature,blockageBefore,blockageAfter,exposure,
      caught,sensitivity,arriving,branch,nearThreshold,saturated};
    this.trace.push(row);
    this.traceAt.set(step,row);
    this.blockage=blockageAfter;
    const reports=s.instrument?.reports;
    if(reports && this.windowIndex<reports.length) {
      const report=reports[this.windowIndex];
      if(step===report.start) {
        this.gauge=0; this.boundActive=false; this.saturated=false;
        this.nearThreshold=false; this.windowBlockageBefore=blockageBefore; this.usableSteps=0;
      }
      if(step>=report.start && step<report.end) {
        if(usable) {
          this.gauge+=caught;
          this.usableSteps++;
          if(this.gauge>=this.kind.capacity) this.boundActive=true;
          if(saturated) this.saturated=true;
          if(nearThreshold) this.nearThreshold=true;
        }
        if(step===report.end-1) {
          this.windows.push({start:report.start,end:report.end,predicted:this.gauge,
            usableSteps:this.usableSteps,boundActive:this.boundActive,
            saturated:this.saturated,nearThreshold:this.nearThreshold,
            blockageBefore:this.windowBlockageBefore,blockageAfter});
          this.windowIndex++;
        }
      }
    }
    return row;
  }

  /** 按报告资料把模型窗口状态转成评分口径。 */
  compare(coverage:number):Reading {
    const binding=this.station.instrument!;
    const supported=coverage>=this.station.minimum-1e-14;
    const reports:ReportResult[]=binding.reports.map((report,k)=>{
      const window=this.windows[k];
      const hasWindow=!!window && window.start===report.start && window.end===report.end;
      const modeled:ReportStatus = !hasWindow||window.usableSteps===0?'missing':
        window.boundActive?'lower':'normal';
      const usable=hasWindow && window.usableSteps>0;
      const predicted=usable?window.predicted:null;
      let residual:number|null=null;
      let evidence=false;
      if(supported && usable) {
        if(report.status==='normal' && modeled==='normal') {
          residual=(predicted!-report.value!)/report.sigma!;
          evidence=true;
        } else if(report.status==='lower' || modeled==='lower') {
          // 下界观测：模型低于下界才产生单向损失；饱和点处取子梯度 0。
          const bound=report.value??this.kind.capacity;
          const sigma=report.sigma??this.station.sigma;
          const gap=predicted!-bound;
          residual=gap<0?gap/sigma:0;
          evidence=report.status!=='missing';
        }
      }
      return {start:report.start,end:report.end,reported:report.status,
        outcome:!usable?'unavailable':report.status==='missing'?'missing':
          modeled==='lower'?'lower':'normal',
        observed:report.value,predicted,
        bound:modeled==='lower'?(report.value??this.kind.capacity):null,
        residual,evidence,
        boundActive:hasWindow&&window.boundActive,
        blockageBefore:hasWindow?window.blockageBefore:this.blockage,
        blockageAfter:hasWindow?window.blockageAfter:this.blockage,
        nearThreshold:hasWindow&&window.nearThreshold,
        iceSaturated:hasWindow&&window.saturated,
        gradientUseful:!!(usable&&residual!==null&&residual!==0
          &&hasWindow&&!window.saturated&&!window.nearThreshold)};
    });
    const scored=reports.filter(r=>r.evidence).length;
    const ice:IceSummary={
      initial:this.trace.length?this.trace[0].blockageBefore:binding.initialIce,
      final:this.blockage,
      maximum:this.trace.reduce((m,r)=>Math.max(m,r.blockageAfter),binding.initialIce),
      saturatedSteps:this.trace.filter(r=>r.saturated).length,
      thresholdSteps:this.trace.filter(r=>r.nearThreshold).length,
      unusableSteps:this.trace.filter(r=>!r.usable).length,
    };
    return {key:this.station.key,start:this.station.start,end:this.station.end,coverage,
      prediction:supported&&this.windows.length?this.windows.at(-1)!.predicted:null,
      observed:null,residual:null,
      state:!supported?'outside':scored?'scored':'unobserved',
      instrument:this.kind.key,reports,ice};
  }

  static loss(reports:ReportResult[]) {
    return reports.reduce((sum,r)=>sum+(r.residual===null?0:r.residual*r.residual/2),0);
  }

  /**
   * 反向扫描：把报告残差沿仪器状态跨期传播回各步沉积场与地面温度场。
   * multipliers 给出时按外部线性权重处理（供转置核对），否则用报告自身残差。
   */
  pullback(reports:ReportResult[],multipliers?:Float64Array,stationIndex=0,totalSteps?:number) {
    const steps=totalSteps??this.trace.length;
    const size=this.mesh.size*PHASES;
    const depositAdj=Array.from({length:steps},()=>new Float64Array(size));
    const surfaceAdjByStep=Array.from({length:steps},()=>new Float64Array(this.mesh.size));
    // 每步的筒量标量伴随 g_t = dL/d M_t（M_t=该步采到的量），缺报步为 0。
    const gaugeWeight=new Map<number,number>();
    const external=multipliers?multipliers[stationIndex]:0;
    for(const report of reports) {
      if(!report.evidence) continue;
      const spec=this.station.instrument!.reports.find(r=>r.start===report.start)!;
      const sigma=spec.sigma??this.station.sigma;
      const weight=(multipliers?external:report.residual??0)/sigma;
      for(let t=report.start;t<report.end;t++) {
        gaugeWeight.set(t,(gaugeWeight.get(t)??0)+weight);
      }
    }
    // λ = dL/d b_{t+1}，只携带来自更晚时间步的证据；缺报步没有筒量项，
    // 但 λ 仍沿覆冰动力学继续传播，不会被清零。
    let lambda=0;
    for(let k=this.trace.length-1;k>=0;k--) {
      const row=this.trace[k];
      const w=gaugeWeight.get(row.step);
      // 动力学暴露量与温度通道只使用“来自后续步”的 λ，不能混入本步筒量种子。
      lambda=this.blockagePullback(row,lambda,depositAdj,surfaceAdjByStep[row.step]);
      if(w!==undefined && w!==0) {
        // M_t = arriving_t·(1-b_t)：筒量对当前沉积的直接梯度，以及对状态 b_t 的种子。
        for(let j=0;j<this.map.ids.length;j++) {
          const offset=PHASES*this.map.ids[j];
          for(let p=0;p<PHASES;p++) {
            depositAdj[row.step][offset+p]+=w*this.map.coefficients[j]*this.station.phases[p]*row.sensitivity;
          }
        }
        lambda-=w*row.arriving;
      }
    }
    // 只有真的落在 c(T) 线性段（温度折点之内、阈值之外）且未截断时，温度梯度才有意义。
    const temperatureUseful=this.trace.some(r=>r.branch==='cold' && !r.saturated &&
      !r.nearThreshold && r.temperature>=-this.kind.thresholdBand-2 &&
      r.temperature<-this.kind.thresholdBand);
    return {depositAdj,surfaceAdjByStep,temperatureUseful};
  }

  /**
   * 覆冰动力学伴随：输入 λ=dL/d b_{t+1}（仅后续步证据），返回 dL/d b_t。
   * 暴露量、温度的梯度在此一次性加到对应场，调用方随后再注入本步筒量种子。
   */
  private blockagePullback(row:StepTrace,lambda:number,
    depositAdj:Float64Array[],surfaceAdj:Float64Array):number {
    if(lambda===0) return 0;
    const band=this.kind.thresholdBand;
    if(row.branch==='cold') {
      // 前向：b_{t+1}=b_t+r·e_t·(1-b_t)·c(T_t)，clamp01 仅在真实截断处令梯度为零。
      const truncated=row.blockageAfter>=1-1e-12 &&
        row.blockageBefore+this.kind.iceRate*row.exposure*(1-row.blockageBefore)*
          Math.min(1,Math.max(0,(-band-row.temperature)/2))>1;
      if(truncated) return 0;
      const coldFactor=Math.min(1,Math.max(0,(-band-row.temperature)/2));
      // 暴露量通道：λ·db/de·de/dD；e=Σ w·ph2·(Σ ph D)，对冰相沉积再乘 ph2。
      const dLde=lambda*this.kind.iceRate*(1-row.blockageBefore)*coldFactor;
      const iceWeight=this.station.phases[2];
      for(let j=0;j<this.map.ids.length;j++) {
        depositAdj[row.step][PHASES*this.map.ids[j]+2]+=
          dLde*this.map.coefficients[j]*iceWeight;
      }
      // 温度通道：Tbar 对各格的导数即 temperatureWeights，伴随按同一权重分摊。
      if(!row.nearThreshold && row.temperature>=-band-2 && row.temperature<-band) {
        const dLdT=lambda*this.kind.iceRate*row.exposure*(1-row.blockageBefore)*(-.5);
        for(let j=0;j<this.map.ids.length;j++) {
          surfaceAdj[this.map.ids[j]]+=dLdT*this.temperatureWeights[j];
        }
      }
      // db_{t+1}/db_t = 1-r·e_t·c。
      const dbDb=1-this.kind.iceRate*row.exposure*coldFactor;
      return lambda*dbDb;
    }
    if(row.branch==='thaw') return lambda*(1-this.kind.thawRate);
    return lambda;
  }
}

/** 与普通 Observer 同接口的覆冰站点观测器，普通站点委托给原有实现。 */
export class InstrumentObserver {
  readonly maps:Footprint[];
  readonly byStep:number[][];
  readonly active:boolean[];
  readonly bytes:number;
  private readonly inner:Observer;
  private readonly timelines:(InstrumentTimeline|null)[];
  private readingsCache:Reading[]=[];

  constructor(readonly mesh:Mesh,readonly stations:Station[],readonly steps:number,
    maximumTerms:number,readonly kinds:Map<string,InstrumentKind>) {
    // 覆冰站点的证据只来自报告窗；把顶层读数置空，避免普通观测器重复评分。
    const plain=stations.map(s=>s.instrument?{...s,value:null}:s);
    this.inner=new Observer(mesh,plain,steps,maximumTerms);
    this.maps=this.inner.maps; this.byStep=this.inner.byStep; this.active=this.inner.active;
    let words=0;
    this.timelines=stations.map(s=>{
      if(!s.instrument) return null;
      const kind=kinds.get(s.instrument.kind);
      need(!!kind,'站点 '+s.key+' 引用了未登记的仪器型式 '+s.instrument.kind);
      const timeline=new InstrumentTimeline(mesh,s,kind!,maximumTerms-words);
      words+=timeline.map.ids.length;
      return timeline;
    });
    this.bytes=this.inner.bytes+words*12+96*this.timelines.filter(Boolean).length;
  }

  record(step:number,field:Float64Array,running:Float64Array,surface:Float64Array) {
    this.inner.record(step,field,running);
    for(const i of this.byStep[step]) this.timelines[i]?.advance(step,field,surface);
  }

  compare(running:Float64Array):Match {
    const base=this.inner.compare(running);
    this.readingsCache=base.readings.map((reading,i)=>{
      const timeline=this.timelines[i];
      return timeline?timeline.compare(this.maps[i].coverage):reading;
    });
    const scored=this.readingsCache.reduce((n,r)=>
      n+(r.reports?r.reports.filter(x=>x.evidence).length:0),0)+base.scored;
    return {readings:this.readingsCache,
      loss:base.loss+this.lossTotal(),scored};
  }

  /** 覆冰仪器报告自身的评分损失；普通站点损失已包含在内部 Observer 中。 */
  lossTotal() {
    return this.readingsCache.reduce((sum,r)=>
      sum+(r.reports?InstrumentTimeline.loss(r.reports):0),0);
  }

  pullback(step:number,readings:Reading[],multipliers?:Float64Array) {
    // 外部线性权重中属于覆冰站点的部分只走仪器伴随，普通观测器须跳过它们。
    let filtered=multipliers;
    if(multipliers) {
      filtered=multipliers.slice();
      this.stations.forEach((s,i)=>{if(s.instrument) filtered![i]=0;});
    }
    return this.inner.pullback(step,readings,filtered);
  }

  /** 覆冰仪器的跨期伴随；普通站点不产出温度通道。返回逐时间步的伴随场。 */
  instrumentPullback(multipliers?:Float64Array) {
    const size=this.mesh.size*PHASES;
    const depositAdj=Array.from({length:this.steps},()=>new Float64Array(size));
    const surfaceAdj=Array.from({length:this.steps},()=>new Float64Array(this.mesh.size));
    const usefulness:Record<string,boolean>={};
    this.timelines.forEach((timeline,i)=>{
      if(!timeline) return;
      const reading=this.readingsCache[i];
      const part=timeline.pullback(reading.reports!,multipliers,i,this.steps);
      part.depositAdj.forEach((row,t)=>{
        for(let j=0;j<size;j++) depositAdj[t][j]+=row[j];
      });
      part.surfaceAdjByStep.forEach((row,t)=>{
        for(let j=0;j<row.length;j++) surfaceAdj[t][j]+=row[j];
      });
      usefulness[this.stations[i].key]=part.temperatureUseful;
    });
    return {depositAdj,surfaceAdj,usefulness};
  }
}
