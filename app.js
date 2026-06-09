'use strict';
/* ═══════════════════════════════════════════════════════════
   MIRAGE Analyzer — app.js
   藤井工藝 / Fujii Kogei
   ・Yahoo Finance v8 API でOHLCV取得（CORSプロキシ自動フォールバック）
   ・Canvas 2D でろうそく足・予測・RSI・MACD・Volume 描画
   ・線形回帰 + ARIMA(auto) 20日予測
   ・HuggingFace Mistral-7B-Instruct チャット連携
═══════════════════════════════════════════════════════════ */

// ── カラーパレット ────────────────────────────────────────
const C = {
  bg:'#0d1117', card:'#161b22', border:'#30363d',
  text:'#e6edf3', sub:'#8b949e',
  green:'#3fb950', red:'#f85149', blue:'#58a6ff',
  yellow:'#d29922', purple:'#bc8cff', orange:'#f0883e',
};

// ── 定数 ─────────────────────────────────────────────────
const ARIMA_API   = 'https://stock-analyzer-api.vercel.app/api/arima'; // デプロイ後に変更
const HF_MODEL    = 'mistralai/Mistral-7B-Instruct-v0.3';
const HF_API      = `https://api-inference.huggingface.co/models/${HF_MODEL}`;
const CORS_PROXY  = 'https://corsproxy.io/?';
const PERIOD_MAP  = { '1mo':['3mo','1d'], '3mo':['6mo','1d'], '6mo':['1y','1d'] };

// ── DOM参照 ───────────────────────────────────────────────
const $          = id => document.getElementById(id);
const tfSym      = $('tf-sym');
const tfShares   = $('tf-shares');
const tfCost     = $('tf-cost');
const btnAnalyze = $('btn-analyze');
const statusEl   = $('status');
const badge      = $('signal-badge');
const loader     = $('loader');
const loaderText = $('loader-text');
const chartWrap  = $('chart-wrap');
const corsNote   = $('cors-note');
const aiPanel    = $('ai-panel');
const aiMessages = $('ai-messages');
const aiInput    = $('ai-input');
const aiSend     = $('ai-send');
const aiToggle   = $('ai-toggle');
const aiHeader   = $('ai-header');
const aiTokenRow = $('ai-token-row');
const aiTokenIn  = $('ai-token-input');
const aiTokenSave= $('ai-token-save');

// ── 状態 ─────────────────────────────────────────────────
let activePeriod = '1mo';
let aiCollapsed  = false;
let chatHistory  = [];
let currentCtx   = null;

// ════════════════════════════════════════════════════════════
//  データ取得
// ════════════════════════════════════════════════════════════
async function fetchOHLCV(symbol, period) {
  const [range, interval] = PERIOD_MAP[period] || ['3mo','1d'];
  const base = `https://query1.finance.yahoo.com/v8/finance/chart/${symbol}` +
               `?range=${range}&interval=${interval}&includePrePost=false`;
  let data;
  try {
    const res = await fetch(base, { headers:{ Accept:'application/json' } });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    data = await res.json();
    corsNote.classList.remove('visible');
  } catch {
    corsNote.classList.add('visible');
    const res = await fetch(CORS_PROXY + encodeURIComponent(base));
    if (!res.ok) throw new Error(`Proxy ${res.status}`);
    data = await res.json();
  }
  const result = data?.chart?.result;
  if (!result) throw new Error(data?.chart?.error?.description || 'データなし');
  const r0 = result[0];
  const ts = r0.timestamp;
  const q  = r0.indicators.quote[0];
  const rows = ts.map((t,i) => ({
    date:   new Date(t * 1000),
    open:   q.open[i],  high: q.high[i],
    low:    q.low[i],   close: q.close[i],
    volume: q.volume[i] || 0,
  })).filter(r => r.open!=null && r.close!=null && r.high!=null && r.low!=null);
  if (rows.length < 5) throw new Error(`データ不足 (${rows.length}件)`);
  return { rows, name: r0.meta?.shortName || symbol };
}

// ════════════════════════════════════════════════════════════
//  テクニカル計算
// ════════════════════════════════════════════════════════════
function sma(arr, n) {
  return arr.map((_,i) => i < n-1 ? null :
    arr.slice(i-n+1,i+1).reduce((a,b)=>a+b,0)/n);
}

function rsi(arr, n=14) {
  const out = new Array(arr.length).fill(null);
  if (arr.length < n+1) return out.map(()=>50);
  let ag=0, al=0;
  for (let i=1; i<=n; i++) {
    const d = arr[i]-arr[i-1];
    if (d>0) ag+=d; else al-=d;
  }
  ag/=n; al/=n;
  for (let i=n; i<arr.length; i++) {
    const d=arr[i]-arr[i-1], g=d>0?d:0, l=d<0?-d:0;
    ag=(ag*(n-1)+g)/n; al=(al*(n-1)+l)/n;
    out[i] = al===0 ? 100 : 100-100/(1+ag/al);
  }
  return out;
}

function ema(arr, n) {
  const k=2/(n+1), out=[arr[0]];
  for (let i=1; i<arr.length; i++) out.push(arr[i]*k+out[i-1]*(1-k));
  return out;
}

function macd(arr, fast=12, slow=26, sig=9) {
  if (arr.length < slow) { const z=arr.map(()=>0); return {ml:z,sl:z,hl:z}; }
  const ef=ema(arr,fast), es=ema(arr,slow);
  const ml=ef.map((v,i)=>v-es[i]);
  const sl=ema(ml,sig);
  const hl=ml.map((v,i)=>v-sl[i]);
  return {ml,sl,hl};
}

function linreg(arr, days=20) {
  const n=arr.length;
  let sx=0,sy=0,sxy=0,sx2=0;
  for (let i=0;i<n;i++){sx+=i;sy+=arr[i];sxy+=i*arr[i];sx2+=i*i;}
  const slope=(n*sxy-sx*sy)/(n*sx2-sx*sx);
  const intercept=(sy-slope*sx)/n;
  const forecast=[];
  for (let i=n;i<n+days;i++) forecast.push(slope*i+intercept);
  return {forecast, slope};
}

function scoring(closes) {
  const cur=closes[closes.length-1];
  if (closes.length<26) return {score:0, reasons:['データ不足'], rv:50};
  let score=0; const reasons=[];
  const rv_arr=rsi(closes);
  const rv=rv_arr.filter(v=>v!==null).slice(-1)[0]||50;
  if      (rv<30){score+=2;reasons.push(`RSI売られ過ぎ(${rv.toFixed(0)})`);}
  else if (rv<45){score+=1;reasons.push(`RSI低め(${rv.toFixed(0)})`);}
  else if (rv>70){score-=2;reasons.push(`RSI買われ過ぎ(${rv.toFixed(0)})`);}
  else if (rv>55){score-=1;reasons.push(`RSI高め(${rv.toFixed(0)})`);}
  const s5=sma(closes,5).filter(v=>v!==null).slice(-1)[0];
  const s25=sma(closes,25).filter(v=>v!==null).slice(-1)[0];
  if (s5&&s25){
    if(s5>s25) {score+=1;reasons.push('GC(SMA5>25)');} else {score-=1;reasons.push('DC(SMA5<25)');}
    if(cur>s5)  {score+=1;reasons.push('終値>SMA5');}   else {score-=1;reasons.push('終値<SMA5');}
  }
  const {hl}=macd(closes);
  if (hl.length>=2){
    const h0=hl[hl.length-1], h1=hl[hl.length-2];
    if      (h0>0&&h1<0) {score+=2;reasons.push('MACDゴールデン');}
    else if (h0>0&&h0>h1){score+=1;reasons.push('MACD上昇中');}
    else if (h0<0&&h1>0) {score-=2;reasons.push('MACDデッドクロス');}
    else if (h0<0&&h0<h1){score-=1;reasons.push('MACD下降中');}
  }
  const {slope}=linreg(closes,20);
  const sp=slope/cur*100;
  if      (sp>0.1) {score+=1;reasons.push(`上昇トレンド(${sp.toFixed(2)}%/日)`);}
  else if (sp<-0.1){score-=1;reasons.push(`下降トレンド(${sp.toFixed(2)}%/日)`);}
  return {score:Math.max(-7,Math.min(7,score)), reasons, rv};
}

const SIG_TABLE=[
  [[5,7],'STRONG BUY',C.green],[[2,4],'BUY',C.green],
  [[-1,1],'NEUTRAL',C.yellow],[[-4,-2],'SELL',C.red],[[-7,-5],'STRONG SELL',C.red],
];
function scoreToSig(sc) {
  for (const [[lo,hi],txt,col] of SIG_TABLE) if(sc>=lo&&sc<=hi) return {txt,col};
  return {txt:'NEUTRAL',col:C.yellow};
}

// ════════════════════════════════════════════════════════════
//  ARIMA API（Vercel）
// ════════════════════════════════════════════════════════════
async function fetchARIMA(closes, days=20) {
  try {
    const res = await fetch(ARIMA_API, {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({closes, days, mode:'auto'}),
    });
    if (!res.ok) throw new Error(`ARIMA ${res.status}`);
    return await res.json();
  } catch(e) {
    console.warn('ARIMA unavailable:', e.message);
    return null;
  }
}

// ════════════════════════════════════════════════════════════
//  Canvas チャート描画
// ════════════════════════════════════════════════════════════
function drawChart(rows, symbol, score, rv, qty, cost, arimaResult=null) {
  chartWrap.querySelectorAll('canvas').forEach(c=>c.remove());
  const closes=rows.map(r=>r.close), opens=rows.map(r=>r.open);
  const highs=rows.map(r=>r.high),   lows=rows.map(r=>r.low);
  const volumes=rows.map(r=>r.volume);
  const cur=closes[closes.length-1];
  const DPR=Math.min(window.devicePixelRatio||1,2);
  const PW=chartWrap.clientWidth||375;
  const LPAD=58,RPAD=8,TPAD=24,BPAD=20;

  function makeCanvas(cssH) {
    const cv=document.createElement('canvas');
    cv.style.cssText=`width:100%;height:${cssH}px;display:block;`;
    cv.width=PW*DPR; cv.height=cssH*DPR;
    chartWrap.appendChild(cv);
    const ctx=cv.getContext('2d');
    ctx.scale(DPR,DPR);
    ctx.fillStyle=C.card; ctx.fillRect(0,0,PW,cssH);
    return {cv,ctx,w:PW,h:cssH};
  }
  const xS=(i,total,w)=>LPAD+(i/(total-1))*(w-LPAD-RPAD);
  const yS=(v,mn,mx,h)=>TPAD+(1-(v-mn)/(mx-mn))*(h-TPAD-BPAD);

  function drawGrid(ctx,w,h,mn,mx,steps=4) {
    ctx.strokeStyle=C.border; ctx.lineWidth=0.5;
    ctx.fillStyle=C.sub; ctx.font='9px sans-serif'; ctx.textAlign='right';
    for (let i=0;i<=steps;i++){
      const v=mn+(mx-mn)*i/steps, y=yS(v,mn,mx,h);
      ctx.beginPath();ctx.moveTo(LPAD,y);ctx.lineTo(w-RPAD,y);ctx.stroke();
      ctx.fillText(v>=1000?v.toFixed(0):v.toFixed(2),LPAD-2,y+3);
    }
  }
  function drawXLabels(ctx,rows,w,h) {
    ctx.fillStyle=C.sub; ctx.font='9px sans-serif'; ctx.textAlign='center';
    const step=Math.max(1,Math.floor(rows.length/6));
    for (let i=0;i<rows.length;i+=step){
      const d=rows[i].date;
      ctx.fillText(`${d.getMonth()+1}/${d.getDate()}`,xS(i,rows.length,w),h-4);
    }
  }

  // ① ろうそく足 + SMA5/SMA25
  {
    const mn=Math.min(...lows)*0.999, mx=Math.max(...highs)*1.001;
    const {ctx,w,h}=makeCanvas(200);
    drawGrid(ctx,w,h,mn,mx);
    const cw=Math.max(2,(w-LPAD-RPAD)/rows.length*0.6);
    rows.forEach((r,i)=>{
      const x=xS(i,rows.length,w),col=r.close>=r.open?C.green:C.red;
      ctx.strokeStyle=col;ctx.lineWidth=1;
      ctx.beginPath();ctx.moveTo(x,yS(r.high,mn,mx,h));ctx.lineTo(x,yS(r.low,mn,mx,h));ctx.stroke();
      ctx.fillStyle=col;
      const top=Math.min(yS(r.open,mn,mx,h),yS(r.close,mn,mx,h));
      ctx.fillRect(x-cw/2,top,cw,Math.max(1,Math.abs(yS(r.open,mn,mx,h)-yS(r.close,mn,mx,h))));
    });
    // SMA5
    const s5=sma(closes,5);
    ctx.strokeStyle=C.blue;ctx.lineWidth=1.2;ctx.beginPath();
    let f=true;
    s5.forEach((v,i)=>{if(v===null)return;const x=xS(i,rows.length,w),y=yS(v,mn,mx,h);f?ctx.moveTo(x,y):ctx.lineTo(x,y);f=false;});
    ctx.stroke();
    // SMA25
    const s25=sma(closes,25);
    ctx.strokeStyle=C.yellow;ctx.lineWidth=1.2;ctx.beginPath();f=true;
    s25.forEach((v,i)=>{if(v===null)return;const x=xS(i,rows.length,w),y=yS(v,mn,mx,h);f?ctx.moveTo(x,y):ctx.lineTo(x,y);f=false;});
    ctx.stroke();
    // 現在値ライン
    const yc=yS(cur,mn,mx,h);
    ctx.setLineDash([4,3]);ctx.strokeStyle=C.sub;ctx.lineWidth=0.7;
    ctx.beginPath();ctx.moveTo(LPAD,yc);ctx.lineTo(w-RPAD,yc);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle=C.text;ctx.font='9px sans-serif';ctx.textAlign='left';
    ctx.fillText(`${cur.toLocaleString()}`,LPAD+4,yc-4);
    // シグナルバッジ
    const {txt:sigt,col:sigc}=scoreToSig(score);
    ctx.fillStyle=sigc;ctx.font='bold 11px sans-serif';ctx.textAlign='left';
    ctx.fillText(`● ${sigt}  (${score>0?'+':''}${score}/7)`,LPAD+4,TPAD+10);
    // 凡例
    ctx.font='9px sans-serif';
    ctx.fillStyle=C.blue;  ctx.fillText('SMA5', LPAD+4,  TPAD+24);
    ctx.fillStyle=C.yellow;ctx.fillText('SMA25',LPAD+44, TPAD+24);
    ctx.fillStyle=C.text;ctx.font='bold 11px sans-serif';
    ctx.fillText(`${symbol}  Candle`,LPAD,14);
    drawXLabels(ctx,rows,w,h);
  }

  // ② 予測折れ線（LinReg + ARIMA）
  {
    const {forecast:lrFc}=linreg(closes,20);
    const lrTgt=lrFc[lrFc.length-1], lrPct=(lrTgt-cur)/cur*100;
    const arFc=arimaResult?.forecast||null;
    const arUp=arimaResult?.ci_upper||null;
    const arLo=arimaResult?.ci_lower||null;
    const arTgt=arimaResult?.target||null;
    const allV=[...closes,...lrFc,...(arFc||[]),...(arUp||[]),...(arLo||[])];
    const mn=Math.min(...allV)*0.997, mx=Math.max(...allV)*1.003;
    const total=closes.length+20;
    const {ctx,w,h}=makeCanvas(180);
    drawGrid(ctx,w,h,mn,mx);
    // 終値
    ctx.strokeStyle=C.blue;ctx.lineWidth=1.5;ctx.beginPath();
    closes.forEach((v,i)=>{const x=xS(i,total,w),y=yS(v,mn,mx,h);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});
    ctx.stroke();
    const fStart=closes.length-1;
    // ARIMA信頼区間
    if (arFc&&arUp&&arLo){
      ctx.fillStyle=C.purple+'20';ctx.beginPath();
      [cur,...arUp].forEach((v,i)=>{const x=xS(fStart+i,total,w),y=yS(v,mn,mx,h);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});
      [...arLo].reverse().forEach((v,i,a)=>{const idx=a.length-1-i;ctx.lineTo(xS(fStart+idx+1,total,w),yS(v,mn,mx,h));});
      ctx.closePath();ctx.fill();
      // ARIMAライン
      ctx.strokeStyle=C.purple;ctx.lineWidth=2;ctx.setLineDash([6,3]);ctx.beginPath();
      [cur,...arFc].forEach((v,i)=>{const x=xS(fStart+i,total,w),y=yS(v,mn,mx,h);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});
      ctx.stroke();ctx.setLineDash([]);
      const arPct=arimaResult.change_pct;
      const yaT=yS(arTgt,mn,mx,h);
      ctx.strokeStyle=C.purple;ctx.lineWidth=0.6;ctx.setLineDash([2,2]);
      ctx.beginPath();ctx.moveTo(LPAD,yaT);ctx.lineTo(w-RPAD,yaT);ctx.stroke();ctx.setLineDash([]);
      ctx.fillStyle=C.purple;ctx.font='9px sans-serif';ctx.textAlign='right';
      ctx.fillText(`ARIMA ${arPct>=0?'+':''}${arPct.toFixed(1)}%  ${arTgt.toFixed(0)}`,w-RPAD,yaT-3);
    }
    // LinRegライン
    const lrc=lrPct>=0?C.blue:C.orange;
    ctx.strokeStyle=lrc;ctx.lineWidth=1.5;ctx.setLineDash([4,4]);ctx.beginPath();
    [cur,...lrFc].forEach((v,i)=>{const x=xS(fStart+i,total,w),y=yS(v,mn,mx,h);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});
    ctx.stroke();ctx.setLineDash([]);
    const ylT=yS(lrTgt,mn,mx,h);
    ctx.fillStyle=lrc;ctx.font='9px sans-serif';ctx.textAlign='left';
    ctx.fillText(`LR ${lrPct>=0?'+':''}${lrPct.toFixed(1)}%  ${lrTgt.toFixed(0)}`,LPAD+2,ylT-3);
    // 凡例
    ctx.font='9px sans-serif';ctx.textAlign='left';
    if (arFc){ctx.fillStyle=C.purple;ctx.fillText('━ ARIMA',LPAD+4,TPAD+10);}
    ctx.fillStyle=lrc;ctx.fillText(arFc?'╌ LinReg':'╌ LinReg',arFc?LPAD+72:LPAD+4,TPAD+10);
    ctx.fillStyle=C.text;ctx.font='bold 11px sans-serif';ctx.fillText('20日予測',LPAD,14);
    drawXLabels(ctx,rows,w,h);
  }

  // ③ RSI
  {
    const rv_arr=rsi(closes);
    const {ctx,w,h}=makeCanvas(100);
    [30,50,70].forEach(v=>{
      const y=yS(v,0,100,h);
      ctx.strokeStyle=C.border;ctx.lineWidth=0.5;
      ctx.beginPath();ctx.moveTo(LPAD,y);ctx.lineTo(w-RPAD,y);ctx.stroke();
      ctx.fillStyle=C.sub;ctx.font='9px sans-serif';ctx.textAlign='right';
      ctx.fillText(v,LPAD-2,y+3);
    });
    ctx.fillStyle=C.red+'18';
    const y70=yS(70,0,100,h),y100=yS(0,0,100,h);
    ctx.fillRect(LPAD,y70,w-LPAD-RPAD,y100-y70);
    ctx.fillStyle=C.green+'18';
    const y30=yS(30,0,100,h),y0=yS(0,0,100,h);
    ctx.fillRect(LPAD,y30,w-LPAD-RPAD,y0-y30);
    ctx.strokeStyle=C.purple;ctx.lineWidth=1.2;ctx.beginPath();let f=true;
    rv_arr.forEach((v,i)=>{if(v===null)return;const x=xS(i,closes.length,w),y=yS(v,0,100,h);f?ctx.moveTo(x,y):ctx.lineTo(x,y);f=false;});
    ctx.stroke();
    ctx.fillStyle=C.text;ctx.font='bold 11px sans-serif';ctx.textAlign='left';
    ctx.fillText(`RSI  ${rv.toFixed(1)}`,LPAD,14);
    drawXLabels(ctx,rows,w,h);
  }

  // ④ MACD
  {
    const {ml,sl,hl}=macd(closes);
    const allM=[...ml,...sl,...hl].filter(v=>isFinite(v));
    const mn=Math.min(...allM), mx=Math.max(...allM);
    const {ctx,w,h}=makeCanvas(100);
    // グリッド
    ctx.strokeStyle=C.border;ctx.lineWidth=0.5;
    [-1,0,1].forEach(i=>{
      const v=mn+(mx-mn)*(i+1)/2.5;
      const y=yS(v,mn,mx,h);
      ctx.beginPath();ctx.moveTo(LPAD,y);ctx.lineTo(w-RPAD,y);ctx.stroke();
    });
    // ヒストグラム
    const bw=Math.max(1,(w-LPAD-RPAD)/hl.length*0.7);
    hl.forEach((v,i)=>{
      const x=xS(i,hl.length,w),y0=yS(0,mn,mx,h),y1=yS(v,mn,mx,h);
      ctx.fillStyle=v>=0?C.green+'bb':C.red+'bb';
      ctx.fillRect(x-bw/2,Math.min(y0,y1),bw,Math.abs(y1-y0));
    });
    // MACD/Signalライン
    ctx.strokeStyle=C.blue;ctx.lineWidth=1;ctx.beginPath();
    ml.forEach((v,i)=>{const x=xS(i,ml.length,w),y=yS(v,mn,mx,h);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});ctx.stroke();
    ctx.strokeStyle=C.orange;ctx.lineWidth=1;ctx.beginPath();
    sl.forEach((v,i)=>{const x=xS(i,sl.length,w),y=yS(v,mn,mx,h);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});ctx.stroke();
    // 凡例
    ctx.font='9px sans-serif';ctx.textAlign='left';
    ctx.fillStyle=C.blue;  ctx.fillText('MACD',  LPAD+4, TPAD+10);
    ctx.fillStyle=C.orange;ctx.fillText('Signal',LPAD+50,TPAD+10);
    ctx.fillStyle=C.text;ctx.font='bold 11px sans-serif';ctx.fillText('MACD',LPAD,14);
    drawXLabels(ctx,rows,w,h);
  }

  // ⑤ Volume
  {
    const mx=Math.max(...volumes)*1.05;
    const {ctx,w,h}=makeCanvas(70);
    const bw=Math.max(1,(w-LPAD-RPAD)/volumes.length*0.75);
    volumes.forEach((v,i)=>{
      const x=xS(i,volumes.length,w),col=rows[i].close>=rows[i].open?C.green:C.red;
      ctx.fillStyle=col+'bb';
      const top=TPAD+(1-v/mx)*(h-TPAD-BPAD);
      ctx.fillRect(x-bw/2,top,bw,h-BPAD-top);
    });
    ctx.fillStyle=C.sub;ctx.font='9px sans-serif';ctx.textAlign='right';
    ctx.fillText(mx>=1e6?`${(mx/1e6).toFixed(1)}M`:`${(mx/1e3).toFixed(0)}K`,LPAD-2,TPAD+10);
    ctx.fillStyle=C.text;ctx.font='bold 11px sans-serif';ctx.textAlign='left';
    ctx.fillText('Volume',LPAD,14);
    drawXLabels(ctx,rows,w,h);
  }
}

// ════════════════════════════════════════════════════════════
//  メイン分析フロー
// ════════════════════════════════════════════════════════════
async function analyze(symbol, period) {
  btnAnalyze.disabled = true;
  badge.classList.remove('visible');
  aiPanel.classList.remove('visible');
  chartWrap.querySelectorAll('canvas').forEach(c=>c.remove());
  loader.classList.add('visible');
  setStatus(`${symbol} データ取得中...`);

  try {
    // 1. OHLCV取得
    const {rows,name} = await fetchOHLCV(symbol, period);
    const closes = rows.map(r=>r.close);
    const cur    = closes[closes.length-1];

    // 2. テクニカル計算
    const {score,reasons,rv} = scoring(closes);
    const {txt:sigTxt,col:sigCol} = scoreToSig(score);
    const {forecast:lrFc} = linreg(closes,20);
    const lrTgt  = lrFc[lrFc.length-1];
    const lrPct  = (lrTgt-cur)/cur*100;

    // 3. ARIMA（非同期・失敗しても続行）
    loaderText.textContent = 'ARIMA予測計算中...';
    const arimaResult = await fetchARIMA(closes, 20);

    const qty  = parseInt(tfShares.value)  || 0;
    const cost = parseFloat(tfCost.value)  || 0;

    loader.classList.remove('visible');

    // 4. チャート描画
    drawChart(rows, symbol, score, rv, qty, cost, arimaResult);

    // 5. シグナルバッジ
    const tgt  = arimaResult ? arimaResult.target     : lrTgt;
    const fpct = arimaResult ? arimaResult.change_pct : lrPct;
    const modelLabel = arimaResult
      ? `${arimaResult.model||'ARIMA'}  AIC:${arimaResult.aic?.toFixed(0)||'--'}`
      : 'LinReg (ARIMA未接続)';

    badge.querySelector('.sig-main').innerHTML =
      `<span style="color:${sigCol}">● ${sigTxt}</span>` +
      `<span style="color:${C.sub};font-size:12px;font-weight:400;margin-left:8px">` +
      `スコア ${score>0?'+':''}${score}/7　RSI ${rv.toFixed(1)}</span>`;

    const arLine = arimaResult
      ? `<span style="color:${C.purple}">ARIMA: ${arimaResult.target.toFixed(0)}円 (${arimaResult.change_pct>=0?'+':''}${arimaResult.change_pct.toFixed(1)}%)</span>`
      : `<span style="color:${C.sub}">ARIMA: 未接続</span>`;
    const lrLine = `<span style="color:${C.blue}">LinReg: ${lrTgt.toFixed(0)}円 (${lrPct>=0?'+':''}${lrPct.toFixed(1)}%)</span>`;

    badge.querySelector('.sig-detail').innerHTML =
      `<span style="color:${C.sub}">モデル: ${modelLabel}</span>\n` +
      `根拠: ${reasons.slice(0,3).join(' / ')}\n` +
      `${arLine}\n${lrLine}`;

    let pnlHTML='';
    if (qty>0&&cost>0){
      const cpnl=qty*cur-qty*cost, epnl=qty*tgt-qty*cost;
      const cpct=cpnl/(qty*cost)*100;
      const cc=cpnl>=0?C.green:C.red, ec=epnl>=0?C.green:C.red;
      pnlHTML=`<div class="sig-pnl">` +
        `${qty}株　取得¥${cost.toLocaleString()}　` +
        `現在損益: <span style="color:${cc}">${cpnl>=0?'+':''}${cpnl.toFixed(0)}円 (${cpct>=0?'+':''}${cpct.toFixed(1)}%)</span>　` +
        `予測損益: <span style="color:${ec}">${epnl>=0?'+':''}${epnl.toFixed(0)}円</span>` +
        `</div>`;
    }
    badge.querySelector('.sig-pnl-wrap').innerHTML = pnlHTML;
    badge.classList.add('visible');

    setStatus(`${symbol}　${name}　¥${cur.toLocaleString()}　${new Date().toLocaleTimeString()}`);

    // 6. AIチャット起動
    currentCtx = {symbol,name,cur,score,sigTxt,reasons,rv,lrPct,
      arPct: arimaResult?arimaResult.change_pct:null,
      arModel: arimaResult?(arimaResult.model||'ARIMA'):'N/A',
      qty, cost};
    showAIPanel();

  } catch(e) {
    loader.classList.remove('visible');
    setStatus(`エラー: ${e.message}`);
    console.error(e);
  } finally {
    btnAnalyze.disabled = false;
    loaderText.textContent = 'データ取得中...';
  }
}

function setStatus(msg) { statusEl.textContent = msg; }

// ════════════════════════════════════════════════════════════
//  AI チャット
// ════════════════════════════════════════════════════════════
const HF_TOKEN_KEY = 'mirage_hf_token';

function getToken()      { return localStorage.getItem(HF_TOKEN_KEY)||''; }
function saveToken(t)    { localStorage.setItem(HF_TOKEN_KEY, t.trim()); }

// 起動時Token復元
window.addEventListener('DOMContentLoaded', () => {
  const t = getToken();
  if (t) { aiTokenIn.value=t; aiTokenRow.style.display='none'; }
});

aiTokenSave.addEventListener('click', () => {
  const t = aiTokenIn.value.trim();
  if (!t.startsWith('hf_')) { aiTokenIn.style.borderColor='var(--red)'; return; }
  saveToken(t);
  aiTokenRow.style.display='none';
  aiTokenIn.style.borderColor='';
});

// 折りたたみ
aiHeader.addEventListener('click', () => {
  aiCollapsed = !aiCollapsed;
  aiMessages.style.display  = aiCollapsed?'none':'flex';
  document.querySelector('.ai-input-row').style.display = aiCollapsed?'none':'flex';
  aiToggle.textContent = aiCollapsed?'▼':'▲';
});

// メッセージ追加
function appendMsg(role, text, thinking=false) {
  const wrap=document.createElement('div');
  wrap.className=`msg ${role}`;
  const label=document.createElement('div');
  label.className='msg-label';
  label.textContent=role==='user'?'YOU':'AI ANALYST';
  const bubble=document.createElement('div');
  bubble.className=`msg-bubble${thinking?' thinking':''}`;
  bubble.textContent=text;
  wrap.appendChild(label); wrap.appendChild(bubble);
  aiMessages.appendChild(wrap);
  aiMessages.scrollTop=aiMessages.scrollHeight;
  return bubble;
}

function clearMessages() { aiMessages.innerHTML=''; chatHistory=[]; }

// Mistral Instruct プロンプト構築
function buildPrompt(userText) {
  const ctx=currentCtx;
  let sys = ctx
    ? `You are MIRAGE, a professional Japanese stock analyst for Fujii Kogei.\n` +
      `Current analysis:\n` +
      `- Symbol: ${ctx.symbol} (${ctx.name})\n` +
      `- Price: ¥${ctx.cur.toFixed(0)}\n` +
      `- Signal: ${ctx.sigTxt} (score ${ctx.score>0?'+':''}${ctx.score}/7)\n` +
      `- RSI: ${ctx.rv.toFixed(1)}\n` +
      `- Basis: ${ctx.reasons.join(', ')}\n` +
      `- LinReg 20d: ${ctx.lrPct>=0?'+':''}${ctx.lrPct.toFixed(1)}%\n` +
      `- ARIMA 20d: ${ctx.arPct!==null?(ctx.arPct>=0?'+':'')+ctx.arPct.toFixed(1)+'%':'N/A'}\n` +
      (ctx.qty>0&&ctx.cost>0
        ? `- Position: ${ctx.qty}株 @¥${ctx.cost}  P&L ${((ctx.qty*ctx.cur-ctx.qty*ctx.cost)>=0?'+':'')}${(ctx.qty*ctx.cur-ctx.qty*ctx.cost).toFixed(0)}円\n`
        : '') +
      `Answer in Japanese if asked in Japanese. Keep under 200 words. Be practical for short-term trading.`
    : `You are MIRAGE, a Japanese stock analyst. Answer concisely.`;

  let prompt = `<s>[INST] ${sys}\n\n`;
  const recent = chatHistory.slice(-6);
  for (let i=0;i<recent.length;i++){
    const m=recent[i];
    if (m.role==='user')      prompt += (i===0?'':' [INST] ') + m.content + ' [/INST] ';
    else                       prompt += m.content + ' </s>';
  }
  prompt += chatHistory.length===0 ? userText+' [/INST]' : ` [INST] ${userText} [/INST]`;
  return prompt;
}

async function callHF(userText) {
  const token = getToken();
  if (!token) { aiTokenRow.style.display='flex'; throw new Error('HF Tokenを設定してください'); }
  const res = await fetch(HF_API, {
    method:'POST',
    headers:{'Authorization':`Bearer ${token}`,'Content-Type':'application/json'},
    body: JSON.stringify({
      inputs: buildPrompt(userText),
      parameters:{ max_new_tokens:300, temperature:0.7, top_p:0.9,
                   repetition_penalty:1.1, return_full_text:false },
    }),
  });
  if (res.status===401) throw new Error('Tokenが無効です');
  if (res.status===503) throw new Error('モデル起動中です（少し待って再送信）');
  if (!res.ok)          throw new Error(`HF API ${res.status}`);
  const data = await res.json();
  let text = (Array.isArray(data)?data[0]?.generated_text:data?.generated_text)||'';
  text = text.replace(/^\s*\[\/INST\]\s*/,'').trim();
  if (data.error) throw new Error(data.error);
  return text || '（応答が空でした）';
}

async function sendMessage(text) {
  if (!text.trim()) return;
  aiSend.disabled=true; aiInput.value=''; aiInput.style.height='auto';
  appendMsg('user',text);
  chatHistory.push({role:'user',content:text});
  const bubble=appendMsg('ai','考え中...',true);
  try {
    const reply=await callHF(text);
    bubble.textContent=reply; bubble.classList.remove('thinking');
    chatHistory.push({role:'assistant',content:reply});
  } catch(e) {
    bubble.textContent=`⚠️ ${e.message}`; bubble.classList.add('thinking');
    chatHistory.pop();
  } finally {
    aiSend.disabled=false; aiInput.focus();
  }
}

aiSend.addEventListener('click',()=>sendMessage(aiInput.value));
aiInput.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMessage(aiInput.value);}
});
aiInput.addEventListener('input',()=>{
  aiInput.style.height='auto';
  aiInput.style.height=Math.min(aiInput.scrollHeight,80)+'px';
});

// 分析完了後にAIパネルを展開して自動コメント生成
function showAIPanel() {
  aiPanel.classList.add('visible');
  if (aiCollapsed) {
    aiCollapsed=false;
    aiMessages.style.display='flex';
    document.querySelector('.ai-input-row').style.display='flex';
    aiToggle.textContent='▲';
  }
  aiAutoComment();
}

async function aiAutoComment() {
  if (!currentCtx) return;
  const {symbol,sigTxt,lrPct,arPct} = currentCtx;
  const prompt =
    `${symbol}の分析結果について、シグナル「${sigTxt}」、` +
    `線形回帰20日予測${lrPct>=0?'+':''}${lrPct.toFixed(1)}%` +
    (arPct!==null?`、ARIMA予測${arPct>=0?'+':''}${arPct.toFixed(1)}%`:'') +
    `をふまえて、デイトレ〜短期投資家向けに要点を3つで簡潔にコメントしてください。`;
  clearMessages();
  const bubble=appendMsg('ai','分析コメントを生成中...',true);
  try {
    const reply=await callHF(prompt);
    bubble.textContent=reply; bubble.classList.remove('thinking');
    chatHistory=[{role:'user',content:prompt},{role:'assistant',content:reply}];
  } catch(e) {
    bubble.textContent=`⚠️ ${e.message}\n\nTokenを設定後、手動で質問できます。`;
    bubble.classList.add('thinking');
    chatHistory=[];
  }
}

// ════════════════════════════════════════════════════════════
//  イベント設定
// ════════════════════════════════════════════════════════════
document.querySelectorAll('.period-btn').forEach(btn=>{
  btn.addEventListener('click',()=>{
    document.querySelectorAll('.period-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    activePeriod=btn.dataset.period;
  });
});

btnAnalyze.addEventListener('click',()=>{
  let sym=tfSym.value.trim().toUpperCase();
  if (!sym){ setStatus('銘柄コードを入力してください'); return; }
  if (!sym.includes('.')) sym+='.T';
  analyze(sym, activePeriod);
});
tfSym.addEventListener('keydown',e=>{ if(e.key==='Enter') btnAnalyze.click(); });

// ── Service Worker登録 ───────────────────────────────────
if ('serviceWorker' in navigator) {
  window.addEventListener('load',()=>{
    navigator.serviceWorker.register('/stock-analyzer/sw.js')
      .catch(e=>console.warn('SW:', e));
  });
}
