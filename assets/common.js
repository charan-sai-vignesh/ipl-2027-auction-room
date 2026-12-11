const A=window.ADV, T=A.teams, TM=Object.fromEntries(T.map(t=>[t.short,t]));
const $=s=>document.querySelector(s);
const cr=n=>n==null?'–':'₹'+(Math.round(n*100)/100)+' Cr';
const sg=n=>n==null?'–':(n>0?'+':n<0?'−':'')+Math.abs(n).toFixed(1);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function masthead(active){
  document.body.insertAdjacentHTML('afterbegin',`<header class="mast"><div class="wrap"><a class="logo" href="index.html">Charan's IPL 2027 <em>Auction Room</em></a><nav class="menu"><a href="index.html" class="${active==='teams'?'on':''}">Teams</a><a href="pool.html" class="${active==='pool'?'on':''}">Player pool</a><a href="how.html" class="${active==='how'?'on':''}">How it works</a></nav></div></header>`);
}
function footer(){
  document.body.insertAdjacentHTML('beforeend',`<footer><div class="wrap">Made by Charan. Built from IPL and T20I ball-by-ball data (2022–2026) and the squads, purses and player pool on iplt20.com (${A.generated}). Forecasts are estimates, not promises — see <a href="how.html">how it works</a>. Unofficial fan project — not affiliated with the IPL or BCCI. Team names and logos belong to their owners.</div></footer>`);
}
const logo=(t,s=44)=>`<img class="badge" style="width:${s}px;height:${s}px" src="${t.logo}" alt="${t.short} logo">`;
