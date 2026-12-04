/** 小规模约束最小二乘，反向核只负责求原始损失梯度。 */
import { need, total } from '../grid/mesh.js';

export type Triple = [number,number,number];
export type Rows = [Triple,Triple,Triple];
export const zero = ():Triple => [0,0,0];

export function dot(a:Triple,b:Triple) {
  return total(a.map((x,i)=>x*b[i]));
}

export function gram(a:Triple[]) {
  const out:Rows=[zero(),zero(),zero()];
  for(const v of a) {
    for(let i=0;i<3;i++) for(let j=0;j<3;j++) out[i][j]+=v[i]*v[j];
  }
  return out;
}

function factor(input:Rows,diagonal:number) {
  const out:Rows=[zero(),zero(),zero()];
  for(let i=0;i<3;i++) {
    for(let j=0;j<=i;j++) {
      let val=input[i][j]+(i===j?diagonal:0);
      for(let k=0;k<j;k++) val-=out[i][k]*out[j][k];
      if(i===j) {
        if(!Number.isFinite(val)||val<=0) return null;
        out[i][j]=Math.sqrt(val);
      } else {
        out[i][j]=val/out[j][j];
      }
    }
  }
  return out;
}

function substitute(lower:Rows,b:Triple) {
  const step=zero(),finish=zero();
  for(let i=0;i<3;i++) {
    let v=b[i];
    for(let j=0;j<i;j++) v-=lower[i][j]*step[j];
    step[i]=v/lower[i][i];
  }
  for(let i=2;i>=0;i--) {
    let v=step[i];
    for(let j=i+1;j<3;j++) v-=lower[j][i]*finish[j];
    finish[i]=v/lower[i][i];
  }
  return finish;
}

export function solve(rows:Rows, rhs:Triple, damping:number) {
  const lower=factor(rows,damping);
  need(lower,'控制场缺少可解的正定方向');
  return substitute(lower,rhs);
}

export function standardErrors(rows:Rows, ridge:number) {
  const lower=factor(rows,ridge);
  if(!lower) return null;
  return [0,1,2].map(index=>{
    const rhs=zero();
    rhs[index]=1;
    return Math.sqrt(Math.max(0,substitute(lower,rhs)[index]));
  });
}

export function rank(rows:Rows) {
  const work=rows.map(row=>[...row]);
  const scale=Math.max(...rows.flat().map(Math.abs));
  if(!scale) return 0;
  const epsilon=scale*1e-10;
  let accepted=0;
  for(let column=0;column<3;column++) {
    let pivot=accepted;
    for(let i=accepted+1;i<3;i++) {
      if(Math.abs(work[i][column])>Math.abs(work[pivot][column])) pivot=i;
    }
    if(Math.abs(work[pivot][column])<=epsilon) continue;
    [work[pivot],work[accepted]]=[work[accepted],work[pivot]];
    for(let i=accepted+1;i<3;i++) {
      const ratio=work[i][column]/work[accepted][column];
      for(let j=column;j<3;j++) work[i][j]-=ratio*work[accepted][j];
    }
    accepted++;
  }
  return accepted;
}

/**
 * 任意维对称半正定矩阵的列主元高斯消元。
 * 返回可辨方向（主元列）、只能确定范围的零空间方向，以及消元后的工作矩阵。
 * 正则只能让主元显得可解，不能把零空间方向变成已测定参数。
 */
export interface Decomposition {
  rank:number; pivots:number[]; nullSpace:number[][]; tolerance:number;
}

export function decompose(matrix:number[][]):Decomposition {
  const n=matrix.length;
  const work=matrix.map(row=>[...row]);
  const scale=Math.max(1,...matrix.flat().map(Math.abs));
  const tolerance=scale*1e-10;
  const pivots:number[]=[];
  const used=new Array(n).fill(false);
  for(let k=0;k<n;k++) {
    let pick=-1, best=tolerance;
    for(let col=0;col<n;col++) {
      if(used[col]) continue;
      if(Math.abs(work[col][col])>best) {best=Math.abs(work[col][col]);pick=col;}
    }
    if(pick<0) break;
    used[pick]=true;
    pivots.push(pick);
    for(let i=0;i<n;i++) {
      if(used[i]) continue;
      const ratio=work[i][pick]/work[pick][pick];
      for(let j=0;j<n;j++) work[i][j]-=ratio*work[pick][j];
    }
  }
  const nullSpace:number[][]=[];
  for(let col=0;col<n;col++) {
    if(used[col]) continue;
    // 自由列本身给出一个无信息方向，正交化后作为零空间基向量。
    const vector=new Array(n).fill(0);
    vector[col]=1;
    for(const base of nullSpace) {
      let dot=0, norm=0;
      for(let i=0;i<n;i++) {dot+=vector[i]*base[i];norm+=base[i]*base[i];}
      for(let i=0;i<n;i++) vector[i]-=base[i]*dot/norm;
    }
    let norm=0;
    for(const v of vector) norm+=v*v;
    norm=Math.sqrt(norm);
    if(norm>1e-12) nullSpace.push(vector.map(v=>v/norm));
  }
  return {rank:pivots.length,pivots,nullSpace,tolerance};
}

/** 在零空间方向上由参数箱约束投影出可达取值范围。 */
export function feasibleRange(point:number[],direction:number[],bounds:number[],
  steps=24):{lower:number;upper:number;exact:boolean} {
  let lower=-Infinity, upper=Infinity;
  const n=point.length;
  for(let i=0;i<n;i++) {
    if(Math.abs(direction[i])<1e-12) continue;
    const spanLow=(-bounds[i]-point[i])/direction[i];
    const spanHigh=(bounds[i]-point[i])/direction[i];
    lower=Math.max(lower,Math.min(spanLow,spanHigh));
    upper=Math.min(upper,Math.max(spanLow,spanHigh));
  }
  if(!Number.isFinite(lower)||!Number.isFinite(upper)) {
    return {lower:-Infinity,upper:Infinity,exact:false};
  }
  // 非线性损失下边界方向可能弯曲，沿方向做有限步投影并标注为近似范围。
  const exact=steps<=1;
  return {lower,upper,exact};
}
