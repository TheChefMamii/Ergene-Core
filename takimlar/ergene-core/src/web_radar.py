import collections
import csv
import io
import json
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

import cv2

from tracker import compute_sector, get_risk_tier, resolve_class_name


DASHBOARD_HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ErgeneCore · Pist FOD Kontrol</title>
<style>
:root{
  --sans:system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;
  --mono:ui-monospace,'Cascadia Mono','SFMono-Regular',Menlo,Consolas,monospace;
}
body[data-theme="night"]{
  --bg:#242623;
  --panel:#1C1E1B;
  --sub:#2B2E29;
  --screen:#0A0B0A;
  --line:#363934;
  --strong:#111210;
  --text:#E6E4DC;
  --muted:#969991;
  --hover:#323530;
  --crit:#D93636;
  --crit-ink:#FFFFFF;
  --warn:#E6A800;
  --warn-ink:#111210;
  --ok:#2B9348;
  --ok-ink:#FFFFFF;
}
body[data-theme="day"]{
  --bg:#E9E6DE;
  --panel:#F5F3EE;
  --sub:#E4E0D6;
  --screen:#1E1E1B;
  --line:#CFCAC0;
  --strong:#181816;
  --text:#181816;
  --muted:#636058;
  --hover:#DBD6CA;
  --crit:#D9431A;
  --crit-ink:#FFFFFF;
  --warn:#D19400;
  --warn-ink:#181816;
  --ok:#1E7A45;
  --ok-ink:#FFFFFF;
}
body[data-mode="operator"] .eng-only{display:none!important;}
*{box-sizing:border-box;}
html,body{
  margin:0;padding:0;min-height:100%;
  background:var(--bg);color:var(--text);
  font-family:var(--sans);font-size:13px;line-height:1.42;
}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums;}

.app-bar{
  background:var(--panel);border-bottom:1px solid var(--line);
  padding:8px 16px;
  display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;
}
.bar-left{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
.app-name{font-size:14px;font-weight:700;letter-spacing:-0.01em;color:var(--text);}

.telem-line{
  display:flex;flex-wrap:wrap;align-items:center;gap:14px;
  font-size:12px;color:var(--muted);
}
.telem-item{display:inline-flex;align-items:baseline;gap:5px;}
.telem-item b{color:var(--text);font-weight:600;}
.telem-item.t-alert{
  background:var(--warn);color:var(--warn-ink);padding:2px 7px;border-radius:2px;font-weight:700;
}
.telem-item.t-alert b{color:var(--warn-ink);}
.telem-item.t-good{
  background:var(--ok);color:var(--ok-ink);padding:2px 7px;border-radius:2px;font-weight:700;
}
.telem-item.t-good b{color:var(--ok-ink);}

.bar-right{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}
.seg{
  display:inline-flex;background:var(--sub);border:1px solid var(--line);border-radius:2px;padding:2px;gap:2px;
}
.seg button{
  appearance:none;background:transparent;border:none;color:var(--muted);
  padding:3px 9px;border-radius:2px;font-size:11px;font-weight:600;cursor:pointer;
}
.seg button:hover{color:var(--text);}
.seg button[aria-pressed="true"]{background:var(--text);color:var(--panel);}
body[data-theme="night"] .seg button[aria-pressed="true"]{color:var(--screen);}

.lamp{
  display:inline-flex;align-items:center;padding:3px 9px;border-radius:2px;
  font-size:11px;font-weight:700;letter-spacing:0.04em;
}
.l-ok{background:var(--ok);color:var(--ok-ink);}
.l-warn{background:var(--warn);color:var(--warn-ink);}
.l-crit{background:var(--crit);color:var(--crit-ink);}

.workspace{
  display:grid;grid-template-columns:minmax(0,1fr) 440px;
  min-height:calc(100vh - 45px);
}
.left-pane{
  display:flex;flex-direction:column;min-width:0;
  border-right:1px solid var(--line);background:var(--bg);
}
.right-pane{
  display:flex;flex-direction:column;min-width:0;
  background:var(--panel);
}

.sec-hdr{
  display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;
  padding:9px 14px;border-bottom:1px solid var(--line);background:var(--panel);
}
.sec-title{font-size:13px;font-weight:600;color:var(--text);}
.sec-meta{font-size:11px;color:var(--muted);}
.tool-row{display:flex;align-items:center;gap:4px;flex-wrap:wrap;}

.ghost-btn{
  appearance:none;background:transparent;color:var(--muted);
  border:1px solid transparent;border-radius:2px;padding:4px 8px;
  font-size:12px;font-weight:500;cursor:pointer;
  transition:background 120ms ease, color 120ms ease, border-color 120ms ease;
}
.ghost-btn:hover{background:var(--hover);color:var(--text);}
.ghost-btn[aria-pressed="true"],.ghost-btn.active-rec{
  background:var(--sub);color:var(--text);border-color:var(--line);font-weight:600;
}
.ghost-btn.active-rec{background:var(--crit);color:var(--crit-ink);border-color:var(--crit);}
.btn{
  appearance:none;background:var(--sub);color:var(--text);
  border:1px solid var(--line);border-radius:2px;padding:5px 10px;
  font-size:12px;font-weight:600;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;
  transition:background 120ms ease;
}
.btn:hover{background:var(--hover);}
.btn:disabled{opacity:0.4;cursor:not-allowed;}
.btn-primary{
  appearance:none;background:var(--text);color:var(--panel);
  border:1px solid var(--text);border-radius:2px;padding:5px 12px;
  font-size:12px;font-weight:600;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;
}
body[data-theme="night"] .btn-primary{color:var(--screen);}
.btn-primary:hover{opacity:0.9;}
.btn-primary:disabled{opacity:0.4;cursor:not-allowed;}
.link-btn{
  appearance:none;background:transparent;border:none;padding:0;
  color:var(--muted);font-size:11px;font-weight:600;text-decoration:underline;cursor:pointer;
}
.link-btn:hover{color:var(--text);}

.ctrl-strip{
  display:flex;flex-wrap:wrap;align-items:center;gap:12px;
  padding:6px 14px;border-bottom:1px solid var(--line);background:var(--sub);
  font-size:12px;color:var(--muted);
}
.ctrl-item{display:inline-flex;align-items:center;gap:7px;}
.ctrl-item input[type=range]{width:96px;accent-color:var(--text);cursor:pointer;}
.ctrl-item b{color:var(--text);min-width:34px;text-align:right;}
.chk-lbl{display:inline-flex;align-items:center;gap:6px;cursor:pointer;color:var(--text);user-select:none;}
.chk-lbl input{accent-color:var(--text);width:14px;height:14px;cursor:pointer;}

.cal-banner{
  display:none;padding:6px 14px;background:var(--warn);color:var(--warn-ink);
  font-size:12px;font-weight:600;align-items:center;justify-content:space-between;
}
.cal-banner.active{display:flex;}

.cam-stage{
  background:var(--screen);padding:10px 14px;border-bottom:1px solid var(--line);
}
.cam-stage:fullscreen{padding:0;display:flex;align-items:center;justify-content:center;background:var(--screen);}
.stream-wrap{position:relative;width:100%;background:var(--screen);overflow:hidden;}
.stream-wrap img#stream{width:100%;height:auto;max-height:66vh;display:block;object-fit:contain;background:var(--screen);}
.stream-grid{
  position:absolute;inset:0;pointer-events:none;
  display:grid;grid-template-columns:repeat(3,1fr);grid-template-rows:repeat(3,1fr);
}
.stream-grid.off{display:none;}
.sg-cell{
  border:1px dashed rgba(230,228,220,0.22);
  padding:4px 6px;font-family:var(--mono);font-size:10px;color:rgba(230,228,220,0.55);
}
.rec-badge{
  position:absolute;top:8px;left:8px;background:var(--crit);color:var(--crit-ink);
  font-size:11px;font-weight:700;padding:3px 8px;border-radius:2px;display:none;align-items:center;gap:6px;
}
.rec-badge.on{display:inline-flex;}

.history-sec{flex:1;display:flex;flex-direction:column;background:var(--panel);}
.filter-tabs{display:flex;align-items:center;gap:4px;flex-wrap:wrap;}
.ftab{
  appearance:none;background:transparent;border:none;border-bottom:2px solid transparent;
  color:var(--muted);padding:4px 8px;font-size:12px;font-weight:500;cursor:pointer;
}
.ftab:hover{color:var(--text);}
.ftab[aria-pressed="true"]{color:var(--text);border-bottom-color:var(--text);font-weight:600;}

.tbl-wrap{overflow-x:auto;padding-bottom:24px;}
table{width:100%;border-collapse:collapse;font-size:12px;}
th{
  color:var(--muted);font-size:11px;font-weight:600;text-align:left;
  padding:8px 12px;border-bottom:1px solid var(--line);white-space:nowrap;
}
td{
  padding:8px 12px;border-bottom:1px solid var(--line);vertical-align:middle;white-space:nowrap;
}
tr:last-child td{border-bottom:none;}
tbody tr{cursor:pointer;}
tbody tr:hover td{background:var(--hover);}
tbody tr.row-sel td{background:var(--sub);}
.empty-row{text-align:center;color:var(--muted);padding:20px;cursor:default;}

.pill{
  display:inline-block;padding:2px 7px;border-radius:2px;
  font-size:10px;font-weight:700;letter-spacing:0.04em;
}
.p-crit{background:var(--crit);color:var(--crit-ink);}
.p-warn{background:var(--warn);color:var(--warn-ink);}
.p-mute{color:var(--muted);font-weight:600;padding:0;}

.insp-sec{padding:12px 14px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:10px;}
.insp-top{display:flex;align-items:flex-start;justify-content:space-between;gap:8px;}
.insp-title{font-size:16px;font-weight:700;margin:0;color:var(--text);}
.insp-sub{font-size:12px;color:var(--muted);margin-top:1px;}

.thumb-stage{background:var(--screen);border:1px solid var(--line);border-radius:2px;cursor:pointer;overflow:hidden;position:relative;}
canvas#thumbCanvas{width:100%;height:auto;display:block;background:var(--screen);}

.meta-rows{display:flex;flex-direction:column;}
.meta-row{
  display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding:5px 0;border-bottom:1px solid var(--line);font-size:12px;
}
.meta-row:last-child{border-bottom:none;}
.meta-k{color:var(--muted);}
.meta-v{color:var(--text);font-weight:600;display:inline-flex;align-items:center;gap:8px;}
.insp-btns{display:flex;gap:6px;}
.insp-btns .btn-primary{flex:1;}

.gal-sec{padding:12px 14px;border-bottom:1px solid var(--line);}
.gal-hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:9px;}
.gallery-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;}
.gal-card{
  appearance:none;text-align:left;cursor:pointer;padding:0;overflow:hidden;
  background:var(--sub);border:1px solid var(--line);border-radius:3px;
  display:flex;flex-direction:column;color:var(--text);
  transition:transform 150ms cubic-bezier(0.2,0.8,0.2,1), border-color 150ms ease;
}
.gal-card:hover{transform:translateY(-2px);border-color:var(--text);}
.gal-card.selected{transform:translateY(-2px);border-color:var(--text);outline:2px solid var(--text);outline-offset:-2px;}
.gal-img{
  position:relative;width:100%;aspect-ratio:1 / 1;background:var(--screen);overflow:hidden;
}
.gal-img canvas{
  width:100%;height:100%;display:block;
  transition:transform 190ms cubic-bezier(0.2,0.8,0.2,1);
}
.gal-card:hover .gal-img canvas{transform:scale(1.04);}
.gal-sec-tag{
  position:absolute;top:5px;left:5px;
  background:var(--strong);color:#FFFFFF;border-radius:2px;
  padding:1px 5px;font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:10px;font-weight:700;
}
.gal-score-tag{
  position:absolute;top:5px;right:5px;
  background:var(--strong);color:#E6E4DC;border-radius:2px;
  padding:1px 4px;font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:10px;font-weight:700;
}
.gal-cap{padding:5px 7px;display:flex;align-items:baseline;justify-content:space-between;gap:4px;}
.gal-name{font-size:12px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.gal-dwell{font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:10px;color:var(--muted);}
.gal-bar{padding:3px 6px;text-align:center;font-size:10px;font-weight:700;letter-spacing:0.05em;}
.gb-crit{background:var(--crit);color:var(--crit-ink);}
.gb-warn{background:var(--warn);color:var(--warn-ink);}
.gb-mute{background:var(--panel);color:var(--muted);border-top:1px solid var(--line);}
.gal-empty{grid-column:1 / -1;text-align:center;color:var(--muted);padding:18px 8px;font-size:12px;}

@media (prefers-reduced-motion: reduce){
  .gal-card,.gal-img canvas,.ghost-btn,.btn{transition:none!important;}
  .gal-card:hover,.gal-card.selected,.gal-card:hover .gal-img canvas{transform:none!important;}
}

.fov-sec{padding:12px 14px 28px 14px;}
.fov-hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;}
.axis-x{
  display:grid;grid-template-columns:20px repeat(3,1fr);gap:5px;margin-bottom:3px;
  font-size:10px;color:var(--muted);text-align:center;
}
.fov-stage{display:grid;grid-template-columns:20px 1fr;gap:5px;align-items:stretch;}
.axis-y{display:grid;grid-template-rows:repeat(3,1fr);gap:5px;font-size:10px;color:var(--muted);}
.axis-y span{display:flex;align-items:center;justify-content:center;writing-mode:vertical-rl;transform:rotate(180deg);}
.sector-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:5px;}
.sec-cell{
  appearance:none;text-align:left;cursor:pointer;
  background:var(--sub);border:1px solid var(--line);border-radius:2px;
  padding:7px 8px;min-height:44px;display:flex;align-items:center;justify-content:space-between;
  color:var(--muted);transition:border-color 120ms ease, background 120ms ease;
}
.sec-cell:hover{border-color:var(--text);color:var(--text);}
.sec-cell.selected{outline:2px solid var(--text);outline-offset:-2px;}
.sec-code{font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:12px;font-weight:700;}
.sec-tag{font-size:10px;font-weight:700;}
.sec-cell.s-CRITICAL{background:var(--crit);border-color:var(--crit);color:var(--crit-ink);}
.sec-cell.s-HIGH,.sec-cell.s-MODERATE{background:var(--warn);border-color:var(--warn);color:var(--warn-ink);}

.toast{
  position:fixed;bottom:16px;right:16px;background:var(--strong);border:1px solid var(--line);
  color:#E6E4DC;padding:8px 13px;border-radius:2px;font-size:12px;font-weight:600;display:none;z-index:110;
}
.modal-bg{
  position:fixed;inset:0;background:rgba(12,12,11,0.84);
  display:none;align-items:center;justify-content:center;padding:16px;z-index:120;
}
.modal-bg.open{display:flex;}
.modal-card{background:var(--panel);border:1px solid var(--line);border-radius:2px;max-width:920px;width:100%;padding:12px;}
.modal-hdr{display:flex;align-items:center;justify-content:space-between;padding-bottom:8px;border-bottom:1px solid var(--line);margin-bottom:10px;font-weight:600;font-size:13px;}
.modal-body img,.modal-body canvas{width:100%;max-height:74vh;object-fit:contain;display:block;background:var(--screen);}
.modal-meta{margin:8px 0 0 0;font-family:var(--mono);font-size:11px;color:var(--muted);}

@media(max-width:1080px){
  .workspace{grid-template-columns:1fr;}
  .left-pane{border-right:none;border-bottom:1px solid var(--line);}
}
@media(max-width:520px){
  .gallery-grid{grid-template-columns:repeat(2,minmax(0,1fr));}
}
</style>
</head>
<body data-theme="night" data-mode="operator">

<header class="app-bar">
  <div class="bar-left">
    <span class="app-name" id="appBrand" title="">ErgeneCore · Pist FOD Kontrol</span>
    <span id="banner" class="lamp l-ok" role="status" aria-atomic="true">Pist Temiz</span>
  </div>

  <div class="telem-line" aria-label="Durum Ozeti">
    <span class="telem-item">Aktif <b class="num" id="fodCount">0</b></span>
    <span class="telem-item eng-only">Akış <b class="num" id="fps">0.0 FPS</b></span>
    <span class="telem-item eng-only">C7x <b class="num" id="c7x">-</b></span>
    <span class="telem-item eng-only">Gecikme <b class="num" id="lat">0.0 ms</b></span>
    <span class="telem-item eng-only">Zoom <b class="num" id="zoom">-</b></span>
    <span class="telem-item eng-only" id="imuTop">IMU <b class="num" id="imu">Pasif</b></span>
    <span class="telem-item eng-only" id="bgTop">Maske <b class="num" id="bgMask">0</b></span>
    <span class="telem-item"><b class="num" id="res-pill">-</b></span>
  </div>

  <div class="bar-right">
    <div class="seg" role="group" aria-label="Mod">
      <button id="btnOp" aria-pressed="true" onclick="setMode('operator')">Operatör</button>
      <button id="btnEng" aria-pressed="false" onclick="setMode('engineer')">Mühendis</button>
    </div>
    <div class="seg" role="group" aria-label="Tema">
      <button id="btnNight" aria-pressed="true" onclick="setTheme('night')">Gece</button>
      <button id="btnDay" aria-pressed="false" onclick="setTheme('day')">Gündüz</button>
    </div>
    <span id="conn" class="lamp l-ok" role="status" aria-atomic="true">CANLI</span>
  </div>
</header>

<div class="workspace">
  <div class="left-pane">
    <div class="sec-hdr">
      <span class="sec-title">Canlı Kamera</span>
      <div class="tool-row">
        <button class="ghost-btn" id="btnCamDrawer" aria-pressed="false" onclick="toggleCamDrawer()">Kamera Ayarları</button>
        <button class="ghost-btn" id="btnOverlayMode" aria-pressed="true" onclick="toggleOverlayMode()" title="CS2 Chams siluet modu ile klasik kutu görünümü arasında geç">Görünüm: Chams</button>
        <button class="ghost-btn" id="btnGridBox" aria-pressed="false" onclick="toggleGridBox()">3×3 ızgara</button>
        <button class="ghost-btn" onclick="calibrateBg(2)">Pist kalibre (2s)</button>
        <button class="ghost-btn" id="btnClrBg" style="display:none;" onclick="clearBg()">Maskeyi sil</button>
        <button class="ghost-btn" onclick="takeSnapshot()">Anlık fotoğraf</button>
        <button class="ghost-btn" id="btn-rec" onclick="toggleRecord()">Video kaydet</button>
        <button class="ghost-btn" id="btn-audio" aria-pressed="false" onclick="toggleAudio()">Sesli alarm</button>
        <a class="ghost-btn" href="/calibrate" style="text-decoration:none;">Oto-Etiket</a>
        <button class="ghost-btn" onclick="toggleFs()">Tam ekran</button>
      </div>
    </div>

    <div class="ctrl-strip eng-only">
      <div class="ctrl-item">
        <span>Güven eşiği</span>
        <input id="conf-slider" type="range" min="0.10" max="0.80" step="0.05" value="0.25" oninput="onConfInput(this.value)">
        <b class="num" id="conf-val">0.25</b>
      </div>
      <label class="chk-lbl" title="Kalibrasyon sonrası model eşiği altındaki yeni nesneleri UnknownFOD olarak yakala">
        <input id="hybrid-chk" type="checkbox" onchange="setHybrid(this.checked)">
        <span>Hibrit FOD (UnknownFOD)</span>
      </label>
      <span class="sec-meta num" id="engCapLine">-</span>
    </div>

    <div class="cal-banner" id="calBar">
      <span>Boş pist kalibrasyonu sürüyor — görüş alanını boş tutun</span>
      <span class="num" id="calRemain">2.0s</span>
    </div>

    <div class="cam-stage" id="video-box">
      <div class="stream-wrap">
        <img id="stream" src="/stream.mjpg" alt="Canlı FOD Akışı" onerror="setTimeout(()=>{this.src='/stream.mjpg?t='+Date.now()},800)">
        <div class="stream-grid off" id="streamGrid">
          <div class="sg-cell">A1</div><div class="sg-cell">A2</div><div class="sg-cell">A3</div>
          <div class="sg-cell">B1</div><div class="sg-cell">B2</div><div class="sg-cell">B3</div>
          <div class="sg-cell">C1</div><div class="sg-cell">C2</div><div class="sg-cell">C3</div>
        </div>
        <div id="rec-badge" class="rec-badge"><span class="num" id="rec-timer">REC 00:00</span></div>
      </div>
    </div>

    <section class="history-sec">
      <div class="sec-hdr">
        <div class="filter-tabs">
          <button id="tab-ev" class="ftab" aria-pressed="true" onclick="showTab('ev')">Yakalama Geçmişi</button>
          <button id="tab-vid" class="ftab" aria-pressed="false" onclick="showTab('vid')">Kayıtlı Videolar (<span id="vid-cnt">0</span>)</button>
        </div>
        <div class="tool-row">
          <div class="filter-tabs" id="ev-filters">
            <button class="ftab" data-ef="ALL" aria-pressed="true" onclick="setEventFilter('ALL')">Tümü</button>
            <button class="ftab" data-ef="CRITICAL" aria-pressed="false" onclick="setEventFilter('CRITICAL')">Kritik</button>
            <button class="ftab" data-ef="HIGH" aria-pressed="false" onclick="setEventFilter('HIGH')">Yüksek</button>
            <button class="ftab" data-ef="MODERATE" aria-pressed="false" onclick="setEventFilter('MODERATE')">Orta</button>
          </div>
          <a class="btn" style="padding:3px 8px;font-size:11px;" href="/api/export.csv" download>CSV</a>
          <a class="btn" style="padding:3px 8px;font-size:11px;" href="/api/export.json" download>JSON</a>
          <button class="btn" style="padding:3px 8px;font-size:11px;" onclick="clearEvents()">Temizle</button>
        </div>
      </div>

      <div id="pane-ev" class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>Saat</th>
              <th class="eng-only">ID</th>
              <th>Cisim</th>
              <th>Sektör</th>
              <th>Risk</th>
              <th class="eng-only">Güven</th>
              <th>Süre</th>
              <th>Kanıt</th>
            </tr>
          </thead>
          <tbody id="events"></tbody>
        </table>
      </div>

      <div id="pane-vid" class="tbl-wrap" style="display:none;">
        <table>
          <thead><tr><th>Dosya</th><th>Tarih</th><th>Boyut</th><th>İşlem</th></tr></thead>
          <tbody id="videos"></tbody>
        </table>
      </div>
    </section>
  </div>

  <aside class="right-pane">
    <section class="insp-sec">
      <div class="insp-top">
        <div>
          <h2 class="insp-title" id="inspTitle">Seçili FOD yok</h2>
          <div class="insp-sub" id="inspSub">Alttaki galeriden veya geçmişten bir tespit seçin</div>
        </div>
        <span class="pill p-mute" id="inspBadge">Temiz</span>
      </div>

      <div class="thumb-stage" onclick="openSelectedModal()" title="Tam boy incele">
        <canvas id="thumbCanvas" width="400" height="175"></canvas>
      </div>

      <div class="meta-rows">
        <div class="meta-row">
          <span class="meta-k">Görüş sektörü ve durum</span>
          <span class="meta-v"><span class="num" id="kvSec">-</span></span>
        </div>
        <div class="meta-row">
          <span class="meta-k">Kalış süresi</span>
          <span class="meta-v num" id="kvDwell">-</span>
        </div>
        <div class="meta-row eng-only">
          <span class="meta-k">Güven ve takip ID</span>
          <span class="meta-v num" id="kvEng">-</span>
        </div>
      </div>

      <div class="insp-btns">
        <button class="btn-primary" id="btnDl" onclick="downloadEvidence()">Kanıtı İndir</button>
        <button class="btn" id="btnBig" onclick="openSelectedModal()">Tam Boy</button>
      </div>
    </section>

    <section class="gal-sec">
      <div class="gal-hdr">
        <span class="sec-title">Aktif Tespitler</span>
        <span class="sec-meta num" id="activeCountTag">0 cisim</span>
      </div>
      <div class="gallery-grid" id="activeGallery"></div>
    </section>

    <section class="fov-sec">
      <div class="fov-hdr">
        <span class="sec-title">Görüş Alanı (A1–C3)</span>
        <button class="link-btn" id="clearSecBtn" style="display:none;" onclick="setSectorFilter(null)">Filtreyi kaldır</button>
      </div>
      <div class="axis-x"><span></span><span>Sol</span><span>Orta</span><span>Sağ</span></div>
      <div class="fov-stage">
        <div class="axis-y"><span>Uzak</span><span>Orta</span><span>Yakın</span></div>
        <div class="sector-grid">
          <button class="sec-cell" id="sec-A1" onclick="setSectorFilter('A1')"><span class="sec-code">A1</span><span class="sec-tag" id="sb-A1"></span></button>
          <button class="sec-cell" id="sec-A2" onclick="setSectorFilter('A2')"><span class="sec-code">A2</span><span class="sec-tag" id="sb-A2"></span></button>
          <button class="sec-cell" id="sec-A3" onclick="setSectorFilter('A3')"><span class="sec-code">A3</span><span class="sec-tag" id="sb-A3"></span></button>
          <button class="sec-cell" id="sec-B1" onclick="setSectorFilter('B1')"><span class="sec-code">B1</span><span class="sec-tag" id="sb-B1"></span></button>
          <button class="sec-cell" id="sec-B2" onclick="setSectorFilter('B2')"><span class="sec-code">B2</span><span class="sec-tag" id="sb-B2"></span></button>
          <button class="sec-cell" id="sec-B3" onclick="setSectorFilter('B3')"><span class="sec-code">B3</span><span class="sec-tag" id="sb-B3"></span></button>
          <button class="sec-cell" id="sec-C1" onclick="setSectorFilter('C1')"><span class="sec-code">C1</span><span class="sec-tag" id="sb-C1"></span></button>
          <button class="sec-cell" id="sec-C2" onclick="setSectorFilter('C2')"><span class="sec-code">C2</span><span class="sec-tag" id="sb-C2"></span></button>
          <button class="sec-cell" id="sec-C3" onclick="setSectorFilter('C3')"><span class="sec-code">C3</span><span class="sec-tag" id="sb-C3"></span></button>
        </div>
      </div>
    </section>
  </aside>
</div>

<div class="modal-bg" id="modal" onclick="if(event.target===this)closeModal()">
  <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="modal-title">
    <div class="modal-hdr">
      <span id="modal-title">Kanıt Fotoğrafı</span>
      <div style="display:flex;gap:8px;">
        <a id="modal-dl" class="btn btn-primary" href="#" download>İndir</a>
        <button class="btn" onclick="closeModal()">Kapat</button>
      </div>
    </div>
    <div class="modal-body">
      <img id="modal-img" src="" alt="Kanıt" style="display:none;">
      <canvas id="modal-canvas" width="640" height="480" style="display:none;"></canvas>
    </div>
    <p class="modal-meta" id="modal-meta"></p>
  </div>
</div>
<div id="toast" class="toast"></div>

<script>
const labels = {
  CLEAR: "Pist Temiz",
  CAUTION_MODERATE: "Orta Risk",
  CAUTION_HIGH: "Yüksek Risk",
  CLOSED_CRITICAL: "PİST KAPALI"
};
const secNames = {
  A1:"Sol-Uzak", A2:"Orta-Uzak", A3:"Sağ-Uzak",
  B1:"Sol-Orta", B2:"Orta-Orta", B3:"Sağ-Orta",
  C1:"Sol-Yakın", C2:"Orta-Yakın", C3:"Sağ-Yakın"
};
const tierSet = new Set(["CRITICAL","HIGH","MODERATE","INFO"]);
const tierTr = {CRITICAL:"KRİTİK", HIGH:"YÜKSEK", MODERATE:"Orta", INFO:"BİLGİ"};
const stateTr = {STATIONARY:"Sabit", MOVING:"Hareketli", SNAPSHOT:"Manuel Kayıt"};
const escMap = {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"};
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => escMap[c] || c);

let theme = "night";
let uiMode = "operator";
let streamDown = false;
let lastFrame = -1;
let isRecording = false;
let audioOn = false;
let audioCtx = null;
let lastBeepTs = 0;
let confTimer = null;
let confDirtyUntil = 0;
let toastTimer = null;

let sectorFilter = null;
let eventFilter = "ALL";
let selectedTrackId = null;
let selectedEventId = null;
let lastGalleryKey = "";
let lastStatus = null;
let lastEvents = [];
const snapCache = new Map();

function setTheme(t){
  theme = t === "day" ? "day" : "night";
  document.body.setAttribute("data-theme", theme);
  document.getElementById("btnNight").setAttribute("aria-pressed", String(theme === "night"));
  document.getElementById("btnDay").setAttribute("aria-pressed", String(theme === "day"));
  lastGalleryKey = "";
}
function setMode(m){
  uiMode = m === "engineer" ? "engineer" : "operator";
  document.body.setAttribute("data-mode", uiMode);
  document.getElementById("btnOp").setAttribute("aria-pressed", String(uiMode === "operator"));
  document.getElementById("btnEng").setAttribute("aria-pressed", String(uiMode === "engineer"));
}
function toggleGridBox(){
  const g = document.getElementById("streamGrid");
  const isOn = g.classList.toggle("off") === false;
  document.getElementById("btnGridBox").setAttribute("aria-pressed", String(isOn));
}
function toast(msg){
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.style.display = "none"; }, 2600);
}
function toggleAudio(){
  audioOn = !audioOn;
  const b = document.getElementById("btn-audio");
  b.setAttribute("aria-pressed", String(audioOn));
  b.textContent = audioOn ? "Sesli alarm: Açık" : "Sesli alarm";
  if(audioOn && !audioCtx){
    try{ audioCtx = new (window.AudioContext || window.webkitAudioContext)(); }catch(_){}
  }
}
function playBeep(freq){
  if(!audioOn || !audioCtx) return;
  const now = Date.now();
  if(now - lastBeepTs < 1500) return;
  lastBeepTs = now;
  try{
    const o = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    o.type = "sine"; o.frequency.value = freq; g.gain.value = 0.08;
    o.connect(g); g.connect(audioCtx.destination);
    o.start(); o.stop(audioCtx.currentTime + 0.16);
  }catch(_){}
}
function toggleFs(){
  const el = document.getElementById("video-box");
  if(!document.fullscreenElement){ el.requestFullscreen?.(); } else { document.exitFullscreen?.(); }
}
function showTab(tab){
  document.getElementById("pane-ev").style.display = tab === "ev" ? "" : "none";
  document.getElementById("pane-vid").style.display = tab === "vid" ? "" : "none";
  document.getElementById("ev-filters").style.display = tab === "ev" ? "flex" : "none";
  document.getElementById("tab-ev").setAttribute("aria-pressed", String(tab === "ev"));
  document.getElementById("tab-vid").setAttribute("aria-pressed", String(tab === "vid"));
  if(tab === "vid") refreshVideos();
}
function setSectorFilter(code){
  sectorFilter = sectorFilter === code ? null : code;
  lastGalleryKey = "";
  if(lastStatus) renderUi(lastStatus, lastEvents);
}
function setEventFilter(ef){
  eventFilter = ef;
  document.querySelectorAll("#ev-filters .ftab").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.ef === ef)));
  if(lastStatus) renderUi(lastStatus, lastEvents);
}
function selectActiveTrack(id){
  selectedEventId = null;
  selectedTrackId = id;
  lastGalleryKey = "";
  if(lastStatus) renderUi(lastStatus, lastEvents);
}
function selectEventRow(eid){
  selectedEventId = eid;
  lastGalleryKey = "";
  if(lastStatus) renderUi(lastStatus, lastEvents);
}

async function postJson(url, body){
  const r = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body || {})});
  return r.json();
}
async function calibrateBg(sec){
  try{
    await postJson("/api/control", {action:"calibrate_bg", duration:sec || 2.0});
    toast("Boş pist öğreniliyor (sabit tutun)...");
  }catch(_){ toast("Kalibrasyon komutu gönderilemedi"); }
}
async function clearBg(){
  try{
    await postJson("/api/control", {action:"clear_bg"});
    toast("Arka plan kalibrasyonu sıfırlandı");
  }catch(_){ toast("İşlem başarısız"); }
}
async function takeSnapshot(){
  try{
    const res = await postJson("/api/snapshot", {});
    toast(res && res.ok ? "Anlık fotoğraf kaydedildi" : ("Fotoğraf alınamadı: " + (res?.error || "hata")));
  }catch(_){ toast("Fotoğraf isteği başarısız"); }
}
async function toggleRecord(){
  try{
    const url = isRecording ? "/api/record/stop" : "/api/record/start";
    const res = await postJson(url, {});
    if(res && res.ok){
      toast(isRecording ? ("Video kaydedildi: " + (res.file || "")) : "Video kaydı başladı");
      refreshVideos();
    }else{ toast("Kayıt hatası: " + (res?.error || "bilinmeyen")); }
  }catch(_){ toast("Kayıt komutu başarısız"); }
}
function onConfInput(val){
  document.getElementById("conf-val").textContent = Number(val).toFixed(2);
  confDirtyUntil = Date.now() + 1200;
  clearTimeout(confTimer);
  confTimer = setTimeout(() => {
    postJson("/api/control", {action:"set_conf", value:Number(val)}).catch(()=>{});
  }, 150);
}
let overlayMode = "chams";
async function toggleOverlayMode(){
  const next = overlayMode === "chams" ? "box" : "chams";
  try{
    const res = await postJson("/api/control", {action:"set_overlay_mode", mode:next});
    if(res && res.ok){
      overlayMode = res.overlay_mode || next;
      const b = document.getElementById("btnOverlayMode");
      if(b){
        b.textContent = overlayMode === "chams" ? "Görünüm: Chams" : "Görünüm: Kutu";
        b.setAttribute("aria-pressed", String(overlayMode === "chams"));
      }
      toast(overlayMode === "chams" ? "CS2 Chams siluet görünümü aktif" : "Klasik kutu görünümü aktif");
    }
  }catch(_){ toast("Görünüm değiştirilemedi"); }
}
async function setHybrid(enabled){
  try{
    await postJson("/api/control", {action:"set_hybrid", enabled:!!enabled});
    toast("Hibrit FOD dedektörü: " + (enabled ? "Açık" : "Kapalı"));
  }catch(_){}
}
async function clearEvents(){
  try{
    await postJson("/api/control", {action:"clear_events"});
    selectedEventId = null;
    toast("Olay geçmişi temizlendi");
  }catch(_){}
}
async function refreshVideos(){
  try{
    const r = await fetch("/api/videos");
    if(!r.ok) return;
    const list = await r.json();
    document.getElementById("vid-cnt").textContent = String(list.length);
    document.getElementById("videos").innerHTML = list.length ? list.map(v => {
      const safeUrl = typeof v.url === "string" && v.url.startsWith("/videos/") ? esc(v.url) : "#";
      return "<tr><td class='num'>" + esc(v.name) + "</td><td class='num'>" + esc(v.mtime_str) + "</td><td class='num'>" + Number(v.size_mb || 0).toFixed(2) + " MB</td><td><a class='btn' style='padding:3px 8px;font-size:11px;' href='" + safeUrl + "' download>İndir</a></td></tr>";
    }).join("") : "<tr><td colspan='4' class='empty-row'>Henüz video kaydı yok</td></tr>";
  }catch(_){}
}

function getInspected(d, evs){
  if(selectedEventId !== null){
    const ev = evs.find(e => e.event_id === selectedEventId);
    if(ev) return ev;
  }
  const fods = d.confirmed_fod || [];
  const filtered = sectorFilter ? fods.filter(x => x.sector_code === sectorFilter) : fods;
  const hit = filtered.find(x => x.track_id === selectedTrackId) || fods.find(x => x.track_id === selectedTrackId);
  if(hit) return hit;
  return filtered[0] || fods[0] || evs[0] || null;
}

function loadSnap(url){
  if(!url) return null;
  let rec = snapCache.get(url);
  if(!rec){
    const img = new Image();
    rec = {img, loaded:false};
    img.onload = () => { rec.loaded = true; };
    img.src = url;
    snapCache.set(url, rec);
  }
  return rec.loaded ? rec.img : null;
}

function drawCropToCanvas(canvas, item){
  if(!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = getComputedStyle(document.body).getPropertyValue("--screen").trim() || "#0A0B0A";
  ctx.fillRect(0, 0, w, h);
  if(!item){
    ctx.fillStyle = "#969991";
    ctx.font = "12px system-ui,sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Görüntü önizlemesi bekleniyor", w / 2, h / 2 + 4);
    ctx.textAlign = "left";
    return;
  }
  const streamImg = document.getElementById("stream");
  const hasStream = streamImg && streamImg.complete && streamImg.naturalWidth > 0 && Array.isArray(item.box) && Array.isArray(item.frame_wh);
  if(hasStream){
    const [fw, fh] = item.frame_wh;
    const nw = streamImg.naturalWidth, nh = streamImg.naturalHeight;
    const sxScale = nw / Math.max(1, fw), syScale = nh / Math.max(1, fh);
    const [bx1, by1, bx2, by2] = item.box;
    const bw = Math.max(16, (bx2 - bx1) * sxScale), bh = Math.max(16, (by2 - by1) * syScale);
    const pad = Math.max(bw, bh) * 0.45 + 16;
    const cx = ((bx1 + bx2) * 0.5) * sxScale, cy = ((by1 + by2) * 0.5) * syScale;
    const side = Math.min(Math.max(nw, nh), Math.max(bw + pad * 2, bh + pad * 2));
    const aspect = w / h;
    let sw = side * (aspect >= 1 ? aspect : 1), sh = side / (aspect >= 1 ? 1 : aspect);
    sw = Math.min(nw, Math.max(32, sw)); sh = Math.min(nh, Math.max(32, sh));
    const rx = Math.max(0, Math.min(nw - sw, cx - sw * 0.5));
    const ry = Math.max(0, Math.min(nh - sh, cy - sh * 0.5));
    try{
      ctx.drawImage(streamImg, rx, ry, sw, sh, 0, 0, w, h);
      if(overlayMode !== "chams"){
        const scaleX = w / sw, scaleY = h / sh;
        const dx1 = (bx1 * sxScale - rx) * scaleX, dy1 = (by1 * syScale - ry) * scaleY;
        ctx.strokeStyle = item.risk_tier === "CRITICAL" ? "#D93636" : "#E6A800";
        ctx.lineWidth = 2;
        ctx.strokeRect(dx1, dy1, bw * scaleX, bh * scaleY);
      }
      return;
    }catch(_){}
  }
  const snapImg = loadSnap(item.snapshot_url);
  if(snapImg){
    const scale = Math.min(w / snapImg.naturalWidth, h / snapImg.naturalHeight);
    const dw = snapImg.naturalWidth * scale, dh = snapImg.naturalHeight * scale;
    ctx.drawImage(snapImg, (w - dw) / 2, (h - dh) / 2, dw, dh);
    return;
  }
  ctx.fillStyle = "#969991";
  ctx.font = "11px ui-monospace,Consolas,monospace";
  ctx.textAlign = "center";
  ctx.fillText((item.class_name || "FOD") + " · " + (item.sector_code || "-"), w / 2, h / 2 + 4);
  ctx.textAlign = "left";
}

function downloadEvidence(){
  if(!lastStatus) return;
  const item = getInspected(lastStatus, lastEvents);
  if(!item) return;
  const a = document.createElement("a");
  if(typeof item.snapshot_url === "string" && item.snapshot_url.startsWith("/snapshots/")){
    a.href = item.snapshot_url;
    a.download = `${item.class_name || "fod"}_${item.sector_code || "X"}.jpg`;
  }else{
    a.href = document.getElementById("thumbCanvas").toDataURL("image/png");
    a.download = `kanit_${(item.class_name || "fod").toLowerCase()}_${item.sector_code || "X"}.png`;
  }
  a.click();
}
function openSelectedModal(){
  if(!lastStatus) return;
  const item = getInspected(lastStatus, lastEvents);
  if(item) openModalFor(item);
}
function openEventSnap(eid, ev){
  if(ev) ev.stopPropagation();
  const item = lastEvents.find(x => x.event_id === eid);
  if(item) openModalFor(item);
}
function openModalFor(item){
  const mImg = document.getElementById("modal-img");
  const mCvs = document.getElementById("modal-canvas");
  const mDl = document.getElementById("modal-dl");
  document.getElementById("modal-title").textContent = `${item.class_name} · ${item.sector || item.sector_code || "-"}`;
  document.getElementById("modal-meta").textContent = `Süre: ${Number(item.dwell_sec || 0).toFixed(1)}s | Güven: ${Number(item.score || 0).toFixed(2)} | Durum: ${stateTr[item.state] || item.state}`;
  if(typeof item.snapshot_url === "string" && item.snapshot_url.startsWith("/snapshots/")){
    mImg.src = item.snapshot_url + "?t=" + Date.now();
    mImg.style.display = "block";
    mCvs.style.display = "none";
    mDl.href = item.snapshot_url;
  }else{
    mImg.style.display = "none";
    mCvs.style.display = "block";
    drawCropToCanvas(mCvs, item);
    mDl.href = mCvs.toDataURL("image/png");
  }
  document.getElementById("modal").classList.add("open");
}
function closeModal(){ document.getElementById("modal").classList.remove("open"); }

function renderGallery(fodRows, selectedItem){
  const host = document.getElementById("activeGallery");
  const key = fodRows.map(x => `${x.track_id}:${x.class_name}:${x.risk_tier}:${x.sector_code}:${selectedEventId === null && selectedItem && selectedItem.track_id === x.track_id ? 1 : 0}`).join("|") + "|" + theme;
  if(key !== lastGalleryKey){
    lastGalleryKey = key;
    if(!fodRows.length){
      host.innerHTML = "<div class='gal-empty'>Bu görüş alanında aktif FOD yok</div>";
      return;
    }
    host.innerHTML = fodRows.map(x => {
      const rt = tierSet.has(x.risk_tier) ? x.risk_tier : "MODERATE";
      const rCls = rt === "CRITICAL" ? "gb-crit" : (rt === "HIGH" ? "gb-warn" : "gb-mute");
      const rLabel = tierTr[rt] || rt;
      const isSel = selectedEventId === null && selectedItem && selectedItem.track_id === x.track_id;
      return "<button class='gal-card" + (isSel ? " selected" : "") + "' onclick='selectActiveTrack(" + Number(x.track_id) + ")'>"
        + "<div class='gal-img'>"
        + "<canvas id='gal-c-" + Number(x.track_id) + "' width='140' height='140'></canvas>"
        + "<span class='gal-sec-tag'>" + esc(x.sector_code) + "</span>"
        + "<span class='gal-score-tag eng-only' id='gal-s-" + Number(x.track_id) + "'>" + Number(x.score || 0).toFixed(2) + "</span>"
        + "</div>"
        + "<div class='gal-cap'>"
        + "<span class='gal-name'>" + esc(x.class_name) + "</span>"
        + "<span class='gal-dwell' id='gal-d-" + Number(x.track_id) + "'>" + Number(x.dwell_sec || 0).toFixed(1) + "s</span>"
        + "</div>"
        + "<div class='gal-bar " + rCls + "'>" + esc(rLabel) + "</div>"
        + "</button>";
    }).join("");
  }else{
    fodRows.forEach(x => {
      const dEl = document.getElementById("gal-d-" + x.track_id);
      const sEl = document.getElementById("gal-s-" + x.track_id);
      if(dEl) dEl.textContent = Number(x.dwell_sec || 0).toFixed(1) + "s";
      if(sEl) sEl.textContent = Number(x.score || 0).toFixed(2);
    });
  }
  fodRows.forEach(x => drawCropToCanvas(document.getElementById("gal-c-" + x.track_id), x));
}

function fmtDur(sec){
  const s = Math.max(0, Math.floor(sec || 0));
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}

function renderUi(d, evs){
  const stKey = ["CLEAR","CAUTION_MODERATE","CAUTION_HIGH","CLOSED_CRITICAL"].includes(d.runway_status) ? d.runway_status : "CLEAR";
  const banner = document.getElementById("banner");
  banner.className = "lamp " + (stKey === "CLOSED_CRITICAL" ? "l-crit" : ((stKey === "CAUTION_HIGH" || stKey === "CAUTION_MODERATE") ? "l-warn" : "l-ok"));
  banner.textContent = labels[stKey];
  if(stKey === "CLOSED_CRITICAL") playBeep(880);
  else if(stKey === "CAUTION_HIGH") playBeep(520);

  const fods = d.confirmed_fod || [];
  document.getElementById("fodCount").textContent = String(fods.length);
  document.getElementById("fps").textContent = Number(d.fps || 0).toFixed(1) + " FPS";
  document.getElementById("c7x").textContent = d.c7x_ms > 0 ? Number(d.c7x_ms).toFixed(1) + " ms" : "-";
  document.getElementById("lat").textContent = Number(d.latency_ms || 0).toFixed(1) + " ms";
  document.getElementById("zoom").textContent = d.zoom_mode || (d.dual_zoom ? "Zoom" : "Tam Kare");
  document.getElementById("res-pill").textContent = d.camera_res || "-";
  document.getElementById("engCapLine").textContent =
    ((d.active_cores || 0) > 0 ? (d.active_cores + "× C7x") : (d.provider || "CPU"))
    + " · NPU kap: " + Number(d.npu_fps_cap || 0).toFixed(0) + " FPS";

  const imu = d.imu || {};
  const imuTop = document.getElementById("imuTop");
  const imuEl = document.getElementById("imu");
  if(imu.available){
    imuEl.textContent = imu.shaking ? ("Sarsıntı " + Number(imu.gyro_dps || 0).toFixed(1) + "°/s") : "Sabit";
    imuTop.className = imu.shaking ? "telem-item eng-only t-alert" : "telem-item eng-only";
  }else{
    imuEl.textContent = "Pasif";
    imuTop.className = "telem-item eng-only";
  }

  const bg = d.bg || {};
  document.getElementById("calBar").className = bg.calibrating ? "cal-banner active" : "cal-banner";
  document.getElementById("calRemain").textContent = Number(bg.remaining_sec || 0).toFixed(1) + "s";
  const bgActive = !!(bg.has_reference || (bg.mask_count || 0) > 0);
  document.getElementById("btnClrBg").style.display = bgActive ? "inline-flex" : "none";
  document.getElementById("bgMask").textContent = String(bg.mask_count || 0);
  document.getElementById("bgTop").className = bgActive ? "telem-item eng-only t-good" : "telem-item eng-only";

  const rec = d.recording || {};
  isRecording = !!rec.recording;
  document.getElementById("rec-badge").classList.toggle("on", isRecording);
  document.getElementById("rec-timer").textContent = "REC " + fmtDur(rec.duration_sec);
  const btnRec = document.getElementById("btn-rec");
  btnRec.textContent = isRecording ? "Kaydı durdur" : "Video kaydet";
  btnRec.classList.toggle("active-rec", isRecording);
  document.getElementById("vid-cnt").textContent = String(rec.video_count || 0);

  if(typeof d.conf_th === "number" && Date.now() > confDirtyUntil){
    document.getElementById("conf-slider").value = d.conf_th.toFixed(2);
    document.getElementById("conf-val").textContent = d.conf_th.toFixed(2);
  }
  if(typeof d.hybrid_enabled === "boolean"){
    document.getElementById("hybrid-chk").checked = d.hybrid_enabled;
  }
  if(typeof d.overlay_mode === "string"){
    overlayMode = d.overlay_mode;
    const ob = document.getElementById("btnOverlayMode");
    if(ob){
      ob.textContent = overlayMode === "chams" ? "Görünüm: Chams" : "Görünüm: Kutu";
      ob.setAttribute("aria-pressed", String(overlayMode === "chams"));
    }
  }

  const item = getInspected(d, evs);
  document.getElementById("btnDl").disabled = !item;
  document.getElementById("btnBig").disabled = !item;
  if(item){
    const rt = tierSet.has(item.risk_tier) ? item.risk_tier : "MODERATE";
    document.getElementById("inspTitle").textContent = item.class_name || "FOD";
    document.getElementById("inspSub").textContent = `${item.sector || item.sector_code || "-"} · ${stateTr[item.state] || item.state || "-"}`;
    const b = document.getElementById("inspBadge");
    b.className = "pill " + (rt === "CRITICAL" ? "p-crit" : (rt === "HIGH" ? "p-warn" : "p-mute"));
    b.textContent = tierTr[rt] || rt;
    document.getElementById("kvSec").textContent = `${item.sector_code || "-"} · ${stateTr[item.state] || item.state || "-"}`;
    document.getElementById("kvDwell").textContent = `${Number(item.dwell_sec || 0).toFixed(1)} s`;
    document.getElementById("kvEng").textContent = `${Number(item.score || 0).toFixed(2)} · #${item.track_id || 0}`;
  }else{
    document.getElementById("inspTitle").textContent = bg.calibrating ? "Kalibrasyon sürüyor" : "Pist temiz";
    document.getElementById("inspSub").textContent = bg.calibrating ? "Statik arka plan öğreniliyor" : "Aktif tespit bulunmuyor";
    const b = document.getElementById("inspBadge");
    b.className = "pill p-mute";
    b.textContent = bg.calibrating ? "Kalibre" : "Temiz";
    ["kvSec","kvDwell","kvEng"].forEach(id => document.getElementById(id).textContent = "-");
  }
  drawCropToCanvas(document.getElementById("thumbCanvas"), item);

  const fodRows = fods.filter(x => !sectorFilter || x.sector_code === sectorFilter);
  document.getElementById("activeCountTag").textContent = `${fodRows.length} cisim`;
  renderGallery(fodRows, item);

  const secMap = d.active_sectors || {};
  for(const code in secNames){
    const el = document.getElementById("sec-" + code);
    const sb = document.getElementById("sb-" + code);
    const tier = tierSet.has(secMap[code]) ? secMap[code] : "";
    el.className = "sec-cell" + (tier ? (" s-" + tier) : "") + (sectorFilter === code ? " selected" : "");
    sb.textContent = tier ? (tierTr[tier] || tier) : "";
  }
  document.getElementById("clearSecBtn").style.display = sectorFilter ? "inline" : "none";

  const evRows = evs.filter(e => eventFilter === "ALL" || e.risk_tier === eventFilter).slice(0, 20);
  document.getElementById("events").innerHTML = evRows.length ? evRows.map(e => {
    const rt = tierSet.has(e.risk_tier) ? e.risk_tier : "MODERATE";
    const cls = rt === "CRITICAL" ? "p-crit" : (rt === "HIGH" ? "p-warn" : "p-mute");
    const selRow = selectedEventId === e.event_id ? "row-sel" : "";
    const snapOk = typeof e.snapshot_url === "string" && e.snapshot_url.startsWith("/snapshots/");
    const snapCell = snapOk ? ("<button class='link-btn' onclick='openEventSnap(" + Number(e.event_id) + ", event)'>Aç</button>") : "-";
    return "<tr class='" + selRow + "' onclick='selectEventRow(" + Number(e.event_id) + ")'>"
      + "<td class='num'>" + esc(e.time_str) + "</td>"
      + "<td class='num eng-only'>#" + esc(e.track_id) + "</td>"
      + "<td><b>" + esc(e.class_name) + "</b></td>"
      + "<td class='num'>" + esc(e.sector_code || e.sector) + "</td>"
      + "<td><span class='pill " + cls + "'>" + esc(tierTr[rt] || rt) + "</span></td>"
      + "<td class='num eng-only'>" + Number(e.score || 0).toFixed(2) + "</td>"
      + "<td class='num'>" + Number(e.dwell_sec || 0).toFixed(1) + "s</td>"
      + "<td>" + snapCell + "</td>"
      + "</tr>";
  }).join("") : "<tr><td colspan='8' class='empty-row'>Bu filtrede kayıt yok</td></tr>";
}

let pollInFlight = false;
let lastStreamResetTs = 0;
function reconnectStream(){
  const now = Date.now();
  if(now - lastStreamResetTs < 1500) return;
  lastStreamResetTs = now;
  const img = document.getElementById("stream");
  if(img) img.src = "/stream.mjpg?t=" + now;
}
document.addEventListener("visibilitychange", () => {
  if(document.visibilityState === "visible") reconnectStream();
});

async function poll(){
  if(pollInFlight) return;
  pollInFlight = true;
  const connEl = document.getElementById("conn");
  const ctrl = (typeof AbortController !== "undefined") ? new AbortController() : null;
  const timer = ctrl ? setTimeout(() => ctrl.abort(), 2500) : null;
  try{
    const r = await fetch("/api/status", ctrl ? {signal: ctrl.signal, cache: "no-store"} : {cache: "no-store"});
    if(!r.ok) throw new Error("http");
    const d = await r.json();
    connEl.textContent = "CANLI";
    connEl.className = "lamp l-ok";

    const curFrame = d.frame_idx || 0;
    const imgEl = document.getElementById("stream");
    const imgBroken = imgEl && imgEl.complete && imgEl.naturalWidth === 0;
    if(streamDown || imgBroken || (lastFrame >= 0 && curFrame < lastFrame)){
      reconnectStream();
      streamDown = false;
    }
    lastFrame = curFrame;
    lastStatus = d;
    lastEvents = d.recent_events || [];
    renderUi(d, lastEvents);
    if(d.camera_isp) renderCamIsp(d.camera_isp);
  }catch(_){
    streamDown = true;
    connEl.textContent = "BAĞLANTI KESİLDİ";
    connEl.className = "lamp l-crit";
  }finally{
    if(timer) clearTimeout(timer);
    pollInFlight = false;
  }
}
setInterval(poll, 350);
poll();
refreshVideos();
(function(){
  let taps = 0, t0 = 0;
  const el = document.getElementById("appBrand");
  if(!el) return;
  el.addEventListener("click", () => {
    const now = Date.now();
    if(now - t0 > 2500) taps = 0;
    t0 = now;
    taps += 1;
    if(taps >= 5){ taps = 0; window.location.href = "/anime"; }
  });
})();

let camDrawerOpen = false;
let camSyncLock = 0;
function toggleCamDrawer(){
  camDrawerOpen = !camDrawerOpen;
  const dr = document.getElementById("camDrawer");
  const bt = document.getElementById("btnCamDrawer");
  if(dr) dr.style.display = camDrawerOpen ? "flex" : "none";
  if(bt) bt.setAttribute("aria-pressed", camDrawerOpen ? "true" : "false");
  if(camDrawerOpen){
    postJson("/api/control", {action:"get_camera_isp"}).then(r => { if(r && r.settings) renderCamIsp(r, true); }).catch(()=>{});
  }
}
function _ispSet(patch, save){
  camSyncLock = Date.now() + 900;
  postJson("/api/control", {action:"set_camera_isp", settings:patch, save:!!save}).then(r => {
    if(r && r.settings) renderCamIsp(r, true);
    const st = document.getElementById("camSaveMsg");
    if(st && save){ st.textContent = "Kalıcı olarak kaydedildi!"; setTimeout(()=>{ st.textContent = ""; }, 2000); }
  }).catch(()=>{});
}
function ispNum(key, val, labelId){
  const el = document.getElementById(labelId);
  if(el) el.textContent = String(val);
  const p = {}; p[key] = Number(val);
  _ispSet(p, false);
}
function ispBool(key, checked){
  const p = {}; p[key] = !!checked;
  _ispSet(p, false);
}
function ispRot(deg){
  _ispSet({rotate_deg: Number(deg)}, false);
}
function ispPreset(name){
  camSyncLock = Date.now() + 900;
  postJson("/api/control", {action:"apply_camera_preset", preset:name, save:false}).then(r => {
    if(r && r.settings) renderCamIsp(r, true);
  }).catch(()=>{});
}
function ispAutoAwb(){
  camSyncLock = Date.now() + 900;
  postJson("/api/control", {action:"auto_awb", save:false}).then(r => {
    if(r && r.settings) renderCamIsp(r, true);
  }).catch(()=>{});
}
function ispSave(){
  _ispSet({}, true);
}
function ispReset(){
  camSyncLock = Date.now() + 900;
  postJson("/api/control", {action:"reset_camera_isp"}).then(r => {
    if(r && r.settings) renderCamIsp(r, true);
    const st = document.getElementById("camSaveMsg");
    if(st){ st.textContent = "Varsayılana sıfırlandı."; setTimeout(()=>{ st.textContent = ""; }, 2000); }
  }).catch(()=>{});
}
function renderCamIsp(isp, force){
  if(!isp) return;
  const m = isp.metrics || {};
  const setTxt = (id, v) => { const e = document.getElementById(id); if(e) e.textContent = v; };
  setTxt("cmLuma", Number(m.luma_mean || 0).toFixed(0));
  setTxt("cmStd", Number(m.contrast_std || 0).toFixed(0));
  setTxt("cmSharp", Number(m.sharpness || 0).toFixed(0));
  setTxt("cmExp", String(m.exp_cur || 0) + " / G" + String(m.gain_cur || 0));
  if(!force && Date.now() < camSyncLock) return;
  const s = isp.settings || {};
  const setVal = (id, vid, v) => {
    const e = document.getElementById(id); if(e) e.value = v;
    const ve = document.getElementById(vid); if(ve) ve.textContent = String(v);
  };
  const setChk = (id, v) => { const e = document.getElementById(id); if(e) e.checked = !!v; };
  setChk("ispFlipH", s.flip_h);
  setChk("ispFlipV", s.flip_v);
  setChk("ispAutoAE", s.auto_exposure);
  const rotSel = document.getElementById("ispRot"); if(rotSel) rotSel.value = String(s.rotate_deg || 0);
  setVal("ispZoom", "ispZoomV", s.digital_zoom ?? 1.0);
  setVal("ispRoiX1", "ispRoiX1V", s.roi_x1 ?? 0);
  setVal("ispRoiX2", "ispRoiX2V", s.roi_x2 ?? 1);
  setVal("ispRoiY1", "ispRoiY1V", s.roi_y1 ?? 0);
  setVal("ispRoiY2", "ispRoiY2V", s.roi_y2 ?? 1);
  setVal("ispBright", "ispBrightV", s.brightness ?? 0);
  setVal("ispCont", "ispContV", s.contrast ?? 1.0);
  setVal("ispGamma", "ispGammaV", s.gamma ?? 0.52);
  setVal("ispVib", "ispVibV", s.vibrance ?? 1.55);
  setVal("ispTemp", "ispTempV", s.temp ?? 0);
  setVal("ispAwbR", "ispAwbRV", s.awb_r ?? 1.0);
  setVal("ispAwbG", "ispAwbGV", s.awb_g ?? 1.0);
  setVal("ispAwbB", "ispAwbBV", s.awb_b ?? 1.0);
  setVal("ispExp", "ispExpV", s.exposure ?? 900);
  setVal("ispGain", "ispGainV", s.analogue_gain ?? 64);
  setVal("ispClahe", "ispClaheV", s.clahe ?? 0);
  setVal("ispSharp", "ispSharpV", s.sharpen ?? 0);
  setVal("ispDenoise", "ispDenoiseV", s.denoise ?? 0);
}
</script>
<aside id="camDrawer" style="display:none;position:fixed;top:52px;right:12px;width:360px;max-height:calc(100vh - 68px);overflow-y:auto;flex-direction:column;gap:10px;background:#0d1422;border:1px solid #2b3f63;border-radius:12px;padding:12px 14px;z-index:900;box-shadow:0 16px 40px rgba(0,0,0,.55);color:#e6edf7;font-size:12px;">
  <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e2d47;padding-bottom:8px;">
    <b style="font-size:13px;color:#93c5fd;">Kamera ISP &amp; Geometri Stüdyosu</b>
    <button class="btn" style="padding:2px 8px;font-size:11px;" onclick="toggleCamDrawer()">Kapat</button>
  </div>
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;background:#111b2e;border:1px solid #1e2d47;border-radius:8px;padding:7px;text-align:center;">
    <div><div style="font-size:10px;color:#94a3b8;">Parlaklık</div><b class="num" id="cmLuma">-</b></div>
    <div><div style="font-size:10px;color:#94a3b8;">Kontrast</div><b class="num" id="cmStd">-</b></div>
    <div><div style="font-size:10px;color:#94a3b8;">Netlik</div><b class="num" id="cmSharp">-</b></div>
    <div><div style="font-size:10px;color:#94a3b8;">Poz/Gain</div><b class="num" id="cmExp">-</b></div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:6px;">
    <button class="btn" style="padding:5px 8px;font-size:11px;" onclick="ispPreset('siyah_pist')">Siyah Pist</button>
    <button class="btn" style="padding:5px 8px;font-size:11px;" onclick="ispPreset('dusuk_isik')">Düşük Işık</button>
    <button class="btn" style="padding:5px 8px;font-size:11px;" onclick="ispPreset('yuksek_kontrast')">Yüksek Kontrast</button>
    <button class="btn" style="padding:5px 8px;font-size:11px;" onclick="ispPreset('dogal')">Doğal</button>
  </div>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;background:#111b2e;border-radius:8px;padding:7px 8px;">
    <label style="display:flex;align-items:center;gap:4px;"><input id="ispFlipH" type="checkbox" onchange="ispBool('flip_h',this.checked)">Flip H</label>
    <label style="display:flex;align-items:center;gap:4px;"><input id="ispFlipV" type="checkbox" onchange="ispBool('flip_v',this.checked)">Flip V</label>
    <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="ispRot(180)">180°</button>
    <select id="ispRot" onchange="ispRot(this.value)" style="background:#0d1422;color:#e6edf7;border:1px solid #2b3f63;border-radius:6px;padding:3px 6px;font-size:11px;">
      <option value="0">0°</option><option value="90">90°</option><option value="180">180°</option><option value="270">270°</option>
    </select>
    <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="ispAutoAwb()">Oto AWB</button>
  </div>
  <div style="display:grid;gap:5px;">
    <div style="display:flex;justify-content:space-between;"><span>Dijital Zoom</span><b class="num" id="ispZoomV">1.0</b></div>
    <input id="ispZoom" type="range" min="1.0" max="2.0" step="0.05" value="1.0" oninput="ispNum('digital_zoom',this.value,'ispZoomV')">
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>ROI Sol</span><b id="ispRoiX1V">0</b></div><input id="ispRoiX1" type="range" min="0" max="0.4" step="0.02" value="0" style="width:100%;" oninput="ispNum('roi_x1',this.value,'ispRoiX1V')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>ROI Sağ</span><b id="ispRoiX2V">1</b></div><input id="ispRoiX2" type="range" min="0.6" max="1" step="0.02" value="1" style="width:100%;" oninput="ispNum('roi_x2',this.value,'ispRoiX2V')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>ROI Üst</span><b id="ispRoiY1V">0</b></div><input id="ispRoiY1" type="range" min="0" max="0.4" step="0.02" value="0" style="width:100%;" oninput="ispNum('roi_y1',this.value,'ispRoiY1V')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>ROI Alt</span><b id="ispRoiY2V">1</b></div><input id="ispRoiY2" type="range" min="0.6" max="1" step="0.02" value="1" style="width:100%;" oninput="ispNum('roi_y2',this.value,'ispRoiY2V')"></div>
    </div>
    <div style="display:flex;justify-content:space-between;"><span>Parlaklık (Brightness)</span><b class="num" id="ispBrightV">0</b></div>
    <input id="ispBright" type="range" min="-60" max="60" step="2" value="0" oninput="ispNum('brightness',this.value,'ispBrightV')">
    <div style="display:flex;justify-content:space-between;"><span>Kontrast (Contrast)</span><b class="num" id="ispContV">1.0</b></div>
    <input id="ispCont" type="range" min="0.5" max="2.0" step="0.05" value="1.0" oninput="ispNum('contrast',this.value,'ispContV')">
    <div style="display:flex;justify-content:space-between;"><span>Gamma</span><b class="num" id="ispGammaV">0.52</b></div>
    <input id="ispGamma" type="range" min="0.35" max="1.20" step="0.02" value="0.52" oninput="ispNum('gamma',this.value,'ispGammaV')">
    <div style="display:flex;justify-content:space-between;"><span>Renk Canlılığı (Vibrance)</span><b class="num" id="ispVibV">1.55</b></div>
    <input id="ispVib" type="range" min="0.5" max="2.2" step="0.05" value="1.55" oninput="ispNum('vibrance',this.value,'ispVibV')">
    <div style="display:flex;justify-content:space-between;"><span>Renk Sıcaklığı (Temp)</span><b class="num" id="ispTempV">0</b></div>
    <input id="ispTemp" type="range" min="-40" max="40" step="2" value="0" oninput="ispNum('temp',this.value,'ispTempV')">
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px;">
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>R</span><b id="ispAwbRV">1.0</b></div><input id="ispAwbR" type="range" min="0.6" max="1.6" step="0.05" value="1.0" style="width:100%;" oninput="ispNum('awb_r',this.value,'ispAwbRV')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>G</span><b id="ispAwbGV">1.0</b></div><input id="ispAwbG" type="range" min="0.6" max="1.6" step="0.05" value="1.0" style="width:100%;" oninput="ispNum('awb_g',this.value,'ispAwbGV')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>B</span><b id="ispAwbBV">1.0</b></div><input id="ispAwbB" type="range" min="0.6" max="1.6" step="0.05" value="1.0" style="width:100%;" oninput="ispNum('awb_b',this.value,'ispAwbBV')"></div>
    </div>
    <label style="display:flex;align-items:center;gap:6px;margin-top:4px;"><input id="ispAutoAE" type="checkbox" checked onchange="ispBool('auto_exposure',this.checked)"><span>OV5647 Oto Pozlama (AE)</span></label>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>Exposure</span><b id="ispExpV">900</b></div><input id="ispExp" type="range" min="40" max="1090" step="10" value="900" style="width:100%;" oninput="ispNum('exposure',this.value,'ispExpV')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>Gain</span><b id="ispGainV">64</b></div><input id="ispGain" type="range" min="16" max="128" step="4" value="64" style="width:100%;" oninput="ispNum('analogue_gain',this.value,'ispGainV')"></div>
    </div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px;">
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>CLAHE</span><b id="ispClaheV">0</b></div><input id="ispClahe" type="range" min="0" max="4" step="0.2" value="0" style="width:100%;" oninput="ispNum('clahe',this.value,'ispClaheV')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>Keskinlik</span><b id="ispSharpV">0</b></div><input id="ispSharp" type="range" min="0" max="2" step="0.1" value="0" style="width:100%;" oninput="ispNum('sharpen',this.value,'ispSharpV')"></div>
      <div><div style="display:flex;justify-content:space-between;font-size:11px;"><span>Denoise</span><b id="ispDenoiseV">0</b></div><input id="ispDenoise" type="range" min="0" max="3" step="1" value="0" style="width:100%;" oninput="ispNum('denoise',this.value,'ispDenoiseV')"></div>
    </div>
  </div>
  <div style="display:flex;gap:8px;margin-top:4px;">
    <button class="btn-primary" style="flex:1;padding:6px;" onclick="ispSave()">Kalıcı Kaydet</button>
    <button class="btn" style="flex:1;padding:6px;" onclick="ispReset()">Sıfırla</button>
  </div>
  <div id="camSaveMsg" style="font-size:11px;color:#86efac;min-height:14px;text-align:center;"></div>
</aside>
</body>
</html>
"""


CALIBRATE_HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ErgeneCore · Kamera Hizalama &amp; Oto-Etiket Stüdyosu</title>
<style>
body{margin:0;padding:14px 18px 28px;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#060a11;color:#e6edf7;}
.wrap{max-width:1360px;margin:0 auto;display:grid;grid-template-columns:1.75fr 1fr;gap:14px;align-items:start;}
.card{background:#0d1422;border:1px solid #1e2d47;border-radius:12px;padding:14px;margin-bottom:14px;}
.top{max-width:1360px;margin:0 auto 12px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;background:#0d1422;border:1px solid #1e2d47;border-radius:12px;padding:10px 14px;}
h1{margin:0;font-size:16px;}
.btn{cursor:pointer;border:1px solid #2b3f63;background:#132038;color:#e6edf7;padding:8px 12px;border-radius:8px;font-size:13px;font-weight:600;text-decoration:none;display:inline-flex;align-items:center;gap:6px;}
.btn:hover{border-color:#38bdf8;background:#1a2d4d;}
.btn-primary{background:rgba(56,189,248,.2);border-color:#38bdf8;color:#e0f2fe;}
.btn-ok{background:rgba(34,197,94,.22);border-color:#22c55e;color:#dcfce7;width:100%;justify-content:center;padding:12px;font-size:14px;}
select{width:100%;padding:9px 10px;border-radius:8px;background:#111b2e;border:1px solid #2b3f63;color:#e6edf7;font-size:13px;margin:6px 0 10px;}
img{width:100%;border-radius:10px;background:#000;display:block;border:1px solid #1e2d47;}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;}
.pill{font-size:11px;font-weight:700;padding:4px 10px;border-radius:999px;background:#111b2e;border:1px solid #2b3f63;color:#93c5fd;}
.counts{display:grid;grid-template-columns:repeat(2,1fr);gap:6px;margin-top:10px;max-height:260px;overflow-y:auto;}
.cnt-item{background:#111b2e;border:1px solid #1e2d47;border-radius:7px;padding:6px 8px;font-size:12px;display:flex;justify-content:space-between;}
.msg{margin-top:10px;padding:8px 10px;border-radius:8px;font-size:12px;background:#111b2e;border:1px solid #2b3f63;color:#bae6fd;min-height:36px;}
@media(max-width:960px){.wrap{grid-template-columns:1fr;}}
</style>
</head>
<body>
<div class="top">
  <h1>ErgeneCore · Kamera Hizalama &amp; Oto-Etiket Stüdyosu</h1>
  <div style="display:flex;gap:8px;align-items:center;">
    <span id="bg-st" class="pill">BG: Bekleniyor</span>
    <span id="res-st" class="pill">Kamera: -</span>
    <a class="btn" href="/">Ana Kokpite Don</a>
  </div>
</div>
<div class="wrap">
  <div class="card">
    <img id="stream" src="/stream.mjpg" alt="Canli Kamera" onerror="setTimeout(()=>{this.src='/stream.mjpg?t='+Date.now()},800)">
    <div class="row">
      <button id="btn-grid" class="btn btn-primary" onclick="toggleGrid()">Hizalama Izgarasi: ACIK</button>
      <button class="btn" onclick="calibrateBg()">1. Bos Pisti Ogren (2sn)</button>
      <button class="btn" onclick="clearBg()">Kalibrasyonu Sifirla</button>
      <button class="btn" onclick="calFlip('flip_h')">Flip H</button>
      <button class="btn" onclick="calFlip('flip_v')">Flip V</button>
      <button class="btn" onclick="calPreset('siyah_pist')">Siyah Pist</button>
      <button class="btn" onclick="calPreset('yuksek_kontrast')">Yuksek Kontrast</button>
      <span id="cal-sharp" class="pill">Netlik: -</span>
    </div>
  </div>
  <div class="card">
    <h3 style="margin:0 0 8px;font-size:13px;color:#93c5fd;text-transform:uppercase;">2. Tek Parca Birak &amp; Oto-Etiketle</h3>
    <p style="margin:0 0 10px;font-size:12px;color:#94a3b8;line-height:1.45;">
      Once kamerayi hizalayip <b>Bos Pisti Ogren</b> tusuna basin. Sonra piste tek bir parca birakin (yesil <b>OTO-ETIKET KUTUSU</b> cikinca) asagidan sinifini secip <b>Space</b> veya dugmeye basin.
    </p>
    <label style="font-size:12px;color:#cbd5e1;font-weight:600;">Etiketlenecek Sinif:</label>
    <select id="cls-sel"><option value="EMPTY_BG">EMPTY_BG (Bos Pist Negatifi)</option></select>
    <button class="btn btn-ok" onclick="captureSample()">Kareyi Kaydet (Space)</button>
    <div id="msg" class="msg">Hazir. Hizalama izgarasi aciliyor...</div>
    <div style="margin-top:12px;font-size:12px;color:#93c5fd;font-weight:700;">Toplanan Veri Seti: <span id="tot-cnt">0</span> kare</div>
    <div id="counts" class="counts"></div>
  </div>
</div>
<script>
let gridOn = true;
async function postCtrl(action, extra){
  const r = await fetch("/api/control", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(Object.assign({action}, extra || {}))});
  return r.json();
}
function setMsg(t){ document.getElementById("msg").textContent = t; }
async function toggleGrid(){
  gridOn = !gridOn;
  document.getElementById("btn-grid").textContent = "Hizalama Izgarasi: " + (gridOn ? "ACIK" : "KAPALI");
  await postCtrl("set_align_grid", {enabled: gridOn});
}
async function calibrateBg(){
  await postCtrl("calibrate_bg", {duration: 2.0});
  setMsg("Bos pist ogreniliyor (2 sn sabit tutun)...");
}
async function clearBg(){
  await postCtrl("clear_bg", {});
  setMsg("Kalibrasyon sifirlandi.");
}
let calIsp = {flip_h: false, flip_v: false};
async function calFlip(k){
  calIsp[k] = !calIsp[k];
  const p = {}; p[k] = calIsp[k];
  await postCtrl("set_camera_isp", {settings: p, save: true});
  setMsg("Kamera ayari guncellendi (" + k + "=" + calIsp[k] + ")");
}
async function calPreset(name){
  await postCtrl("apply_camera_preset", {preset: name, save: true});
  setMsg("Kamera profili uygulandi: " + name);
}
function esc(v){ return String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c] || c)); }
function renderStats(d){
  document.getElementById("tot-cnt").textContent = String(d.total || 0);
  const by = d.by_class || {};
  const keys = Object.keys(by).sort();
  document.getElementById("counts").innerHTML = keys.length ? keys.map(k => "<div class='cnt-item'><span>" + esc(k) + "</span><b>" + esc(by[k]) + "</b></div>").join("") : "<div style='color:#64748b;font-size:12px;'>Henuz kare kaydedilmedi</div>";
}
async function captureSample(){
  const cls = document.getElementById("cls-sel").value;
  setMsg("Kaydediliyor...");
  const res = await postCtrl("capture_labeled", {class_name: cls});
  if(res.ok){
    setMsg("Kaydedildi: " + res.file + " (" + res.boxes + " kutu)");
    renderStats(res);
  }else{
    setMsg("Uyari: " + (res.error || "kayit basarisiz"));
  }
}
async function init(){
  await postCtrl("set_align_grid", {enabled: true});
  const st = await postCtrl("dataset_stats", {});
  if(st && st.classes){
    const sel = document.getElementById("cls-sel");
    st.classes.forEach(c => { const o = document.createElement("option"); o.value = c; o.textContent = c; sel.appendChild(o); });
    renderStats(st);
  }
  setMsg("Hizalama izgarasi acik. Kamerayi pistin ustune sabitleyip Bos Pisti Ogren tusuna basin.");
}
async function poll(){
  try{
    const r = await fetch("/api/status");
    const d = await r.json();
    if(d.camera_res) document.getElementById("res-st").textContent = "Kamera: " + d.camera_res;
    const bg = d.bg || {};
    document.getElementById("bg-st").textContent = bg.calibrating ? ("BG: Ogreniyor " + bg.remaining_sec + "s") : (bg.has_reference ? "BG: REF AKTIF" : "BG: Pasif");
    if(d.camera_isp && d.camera_isp.metrics){
      const m = d.camera_isp.metrics;
      const el = document.getElementById("cal-sharp");
      if(el) el.textContent = "Netlik: " + Math.round(m.sharpness || 0) + " | Luma: " + Math.round(m.luma_mean || 0);
    }
  }catch(_){}
}
window.addEventListener("keydown", e => {
  if(e.code === "Space" && document.activeElement.tagName !== "SELECT"){ e.preventDefault(); captureSample(); }
});
window.addEventListener("beforeunload", () => { navigator.sendBeacon("/api/control", JSON.stringify({action:"set_align_grid", enabled:false})); });
init();
setInterval(poll, 600);
</script>
</body>
</html>
"""

ANIME_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ergene-chan · Pist FOD Radar (Gizli Mod)</title>
<style>
:root{
  --bg1:#160b24; --bg2:#24113a; --card:rgba(36,19,58,0.82);
  --border:rgba(255,154,213,0.32); --pink:#ff79c6; --pink2:#ffb3e0;
  --cyan:#7ce8ff; --mint:#6ef7c8; --warn:#ffd166; --crit:#ff4d79; --text:#fff5fb; --mute:#d4b8dc;
}
*{box-sizing:border-box;}
body{
  margin:0; min-height:100vh; color:var(--text);
  font-family:"Segoe UI","Noto Sans",system-ui,sans-serif;
  background:radial-gradient(circle at 15% 10%, #3a1659 0%, var(--bg1) 48%, #0e0718 100%);
  overflow-x:hidden;
}
.petals{position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:0;}
.petal{
  position:absolute; top:-24px; width:14px; height:10px;
  background:radial-gradient(circle at 30% 30%, #ffd6ee, #ff79c6);
  border-radius:70% 30% 70% 30%; opacity:.55;
  animation:fall linear infinite;
}
@keyframes fall{
  0%{transform:translateY(-20px) rotate(0deg) translateX(0);}
  50%{transform:translateY(50vh) rotate(180deg) translateX(26px);}
  100%{transform:translateY(105vh) rotate(360deg) translateX(-18px);}
}
.shell{position:relative;z-index:1;max-width:1420px;margin:0 auto;padding:12px 16px 24px;}
.top{
  display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
  background:var(--card);border:1px solid var(--border);border-radius:16px;padding:10px 16px;
  backdrop-filter:blur(10px);box-shadow:0 8px 30px rgba(255,121,198,0.14);
}
.brand{display:flex;align-items:center;gap:10px;}
.brand h1{margin:0;font-size:17px;letter-spacing:.3px;background:linear-gradient(90deg,#ffb3e0,#7ce8ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.lamp{font-size:12px;font-weight:800;padding:4px 12px;border-radius:999px;border:1px solid transparent;}
.l-ok{background:rgba(110,247,200,.16);color:var(--mint);border-color:rgba(110,247,200,.45);}
.l-warn{background:rgba(255,209,102,.18);color:var(--warn);border-color:rgba(255,209,102,.5);}
.l-crit{background:rgba(255,77,121,.22);color:#ff94b0;border-color:rgba(255,77,121,.65);animation:pulse 1s infinite;}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(255,77,121,.45);}50%{box-shadow:0 0 0 8px rgba(255,77,121,0);}}
.pills{display:flex;gap:8px;flex-wrap:wrap;align-items:center;}
.pill{font-size:12px;padding:4px 10px;border-radius:999px;background:rgba(255,255,255,.07);border:1px solid var(--border);color:var(--pink2);font-variant-numeric:tabular-nums;}
.btn{
  cursor:pointer;border:1px solid var(--border);background:rgba(255,121,198,.16);color:var(--text);
  border-radius:10px;padding:6px 12px;font-size:12px;font-weight:700;text-decoration:none;transition:.15s;
}
.btn:hover{background:rgba(255,121,198,.32);transform:translateY(-1px);}
.btn-cyan{background:rgba(124,232,255,.15);border-color:rgba(124,232,255,.45);color:#d7f9ff;}
.grid{display:grid;grid-template-columns:1.65fr 1fr;gap:14px;margin-top:14px;align-items:start;}
.card{
  background:var(--card);border:1px solid var(--border);border-radius:18px;padding:14px;
  backdrop-filter:blur(10px);box-shadow:0 12px 32px rgba(0,0,0,.32);
}
.stream-box{position:relative;border-radius:14px;overflow:hidden;border:2px solid rgba(255,121,198,.45);background:#090411;}
.stream-box img{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;}
.toolbar{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;}
.mascot-card{display:flex;flex-direction:column;align-items:center;text-align:center;gap:10px;}
.bubble{
  width:100%;background:rgba(255,255,255,.08);border:1px solid rgba(255,179,224,.5);
  border-radius:14px;padding:10px 14px;font-size:13px;line-height:1.45;color:#fff;font-weight:600;
}
.svg-wrap{width:230px;height:230px;filter:drop-shadow(0 8px 20px rgba(255,121,198,.32));animation:floaty 3.4s ease-in-out infinite;}
@keyframes floaty{0%,100%{transform:translateY(0);}50%{transform:translateY(-6px);}}
.fod-list{width:100%;display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:6px;max-height:260px;overflow-y:auto;}
.fod-item{
  background:rgba(15,8,28,.75);border:1px solid var(--border);border-radius:12px;padding:8px 10px;
  text-align:left;font-size:12px;display:flex;flex-direction:column;gap:3px;
}
.fod-item.crit{border-color:rgba(255,77,121,.75);box-shadow:inset 0 0 12px rgba(255,77,121,.16);}
.fod-item.high{border-color:rgba(255,209,102,.65);}
.fod-head{display:flex;justify-content:space-between;font-weight:800;}
.fod-meta{color:var(--mute);font-size:11px;}
@media(max-width:980px){.grid{grid-template-columns:1fr;}}
</style>
</head>
<body>
<div class="petals" id="petals"></div>
<div class="shell">
  <header class="top">
    <div class="brand">
      <h1>Ergene-chan ★ Pist FOD Radar</h1>
      <span id="aBanner" class="lamp l-ok">Pist Temiz ✨</span>
    </div>
    <div class="pills">
      <span class="pill">Akış <b id="aFps">0.0</b> FPS</span>
      <span class="pill">C7x <b id="aC7x">-</b> ms</span>
      <span class="pill">Gecikme <b id="aLat">0.0</b> ms</span>
      <span class="pill">Aktif <b id="aCnt">0</b></span>
      <span id="aConn" class="lamp l-ok">CANLI</span>
      <a class="btn btn-cyan" href="/">Ana Kokpite Dön</a>
    </div>
  </header>

  <div class="grid">
    <section class="card">
      <div class="stream-box">
        <img id="aStream" src="/stream.mjpg" alt="Canlı FOD Akışı" onerror="setTimeout(()=>{this.src='/stream.mjpg?t='+Date.now()},800)">
      </div>
      <div class="toolbar">
        <button class="btn" id="aBtnOv" onclick="toggleOv()">Görünüm: Chams</button>
        <button class="btn" onclick="calBg()">Pist Kalibre (2s)</button>
        <button class="btn" onclick="takeSnap()">Anlık Fotoğraf</button>
        <a class="btn btn-cyan" href="/calibrate">Oto-Etiket Stüdyosu</a>
      </div>
    </section>

    <aside class="card mascot-card">
      <div class="svg-wrap" aria-label="Ergene-chan Maskot">
        <svg viewBox="0 0 240 240" width="230" height="230" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="hairG" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#ff99dc"/><stop offset="55%" stop-color="#c97bff"/><stop offset="100%" stop-color="#7c5cff"/>
            </linearGradient>
            <linearGradient id="suitG" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#2a1a4a"/><stop offset="100%" stop-color="#170d2b"/>
            </linearGradient>
            <linearGradient id="eyeG" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#7ce8ff"/><stop offset="100%" stop-color="#ff79c6"/>
            </linearGradient>
          </defs>
          <!-- Halo ring -->
          <circle cx="120" cy="118" r="104" fill="none" stroke="rgba(255,154,213,0.35)" stroke-width="2" stroke-dasharray="6 6"/>
          <!-- Back hair & twin tails -->
          <path d="M52 108 C24 132, 22 188, 44 218 C64 202, 70 166, 74 134 Z" fill="url(#hairG)"/>
          <path d="M188 108 C216 132, 218 188, 196 218 C176 202, 170 166, 166 134 Z" fill="url(#hairG)"/>
          <ellipse cx="120" cy="106" rx="64" ry="66" fill="url(#hairG)"/>
          <!-- Aviation uniform shoulders -->
          <path d="M62 222 C66 184, 90 172, 120 172 C150 172, 174 184, 178 222 Z" fill="url(#suitG)" stroke="#ff99dc" stroke-width="2"/>
          <path d="M104 174 L120 202 L136 174 Z" fill="#fff5fb"/>
          <polygon points="120,188 112,204 120,218 128,204" fill="#ff79c6"/>
          <!-- Neck & face -->
          <rect x="109" y="152" width="22" height="26" rx="10" fill="#ffe4d6"/>
          <path d="M72 106 C72 146, 92 164, 120 164 C148 164, 168 146, 168 106 C168 72, 146 56, 120 56 C94 56, 72 72, 72 106 Z" fill="#ffece1"/>
          <!-- Blush -->
          <ellipse cx="89" cy="130" rx="11" ry="6" fill="#ff85b3" opacity="0.45"/>
          <ellipse cx="151" cy="130" rx="11" ry="6" fill="#ff85b3" opacity="0.45"/>
          <!-- Front bangs -->
          <path d="M64 102 C68 62, 92 44, 120 44 C148 44, 172 62, 176 102 C164 84, 152 76, 142 96 C134 78, 124 72, 118 96 C110 76, 96 76, 86 98 C78 82, 70 86, 64 102 Z" fill="url(#hairG)"/>
          <!-- Aviation headset -->
          <path d="M58 108 C58 58, 86 34, 120 34 C154 34, 182 58, 182 108" fill="none" stroke="#7ce8ff" stroke-width="5" stroke-linecap="round"/>
          <rect x="50" y="98" width="16" height="32" rx="8" fill="#23133b" stroke="#7ce8ff" stroke-width="2.5"/>
          <rect x="174" y="98" width="16" height="32" rx="8" fill="#23133b" stroke="#7ce8ff" stroke-width="2.5"/>
          <path d="M60 128 C66 146, 88 152, 108 150" fill="none" stroke="#7ce8ff" stroke-width="2.5" stroke-linecap="round"/>
          <circle cx="110" cy="150" r="4" fill="#ff79c6"/>
          <!-- Sakura hairpin -->
          <g transform="translate(154,68)">
            <circle cx="0" cy="-6" r="5" fill="#ffd6ee"/><circle cx="6" cy="-1" r="5" fill="#ffb3e0"/>
            <circle cx="4" cy="6" r="5" fill="#ffd6ee"/><circle cx="-4" cy="6" r="5" fill="#ffb3e0"/>
            <circle cx="-6" cy="-1" r="5" fill="#ffd6ee"/><circle cx="0" cy="1" r="3" fill="#ffd166"/>
          </g>
          <!-- Dynamic Eyes: HAPPY (CLEAR) -->
          <g id="eyesClear">
            <ellipse cx="97" cy="114" rx="11" ry="13" fill="#231238"/>
            <ellipse cx="97" cy="116" rx="8" ry="9" fill="url(#eyeG)"/>
            <circle cx="93" cy="109" r="3.5" fill="#fff"/><circle cx="101" cy="119" r="2" fill="#fff"/>
            <ellipse cx="143" cy="114" rx="11" ry="13" fill="#231238"/>
            <ellipse cx="143" cy="116" rx="8" ry="9" fill="url(#eyeG)"/>
            <circle cx="139" cy="109" r="3.5" fill="#fff"/><circle cx="147" cy="119" r="2" fill="#fff"/>
            <path d="M112 140 Q120 148 128 140" fill="none" stroke="#d95b8a" stroke-width="3" stroke-linecap="round"/>
          </g>
          <!-- Dynamic Eyes: ALERT (CAUTION) -->
          <g id="eyesWarn" style="display:none;">
            <ellipse cx="97" cy="115" rx="11" ry="11" fill="#231238"/>
            <ellipse cx="97" cy="116" rx="7" ry="7" fill="#ffd166"/>
            <circle cx="94" cy="111" r="3" fill="#fff"/>
            <ellipse cx="143" cy="115" rx="11" ry="11" fill="#231238"/>
            <ellipse cx="143" cy="116" rx="7" ry="7" fill="#ffd166"/>
            <circle cx="140" cy="111" r="3" fill="#fff"/>
            <path d="M84 100 L108 104 M156 100 L132 104" stroke="#6b2d6c" stroke-width="3" stroke-linecap="round"/>
            <ellipse cx="120" cy="143" rx="5" ry="4" fill="#d95b8a"/>
          </g>
          <!-- Dynamic Eyes: CRITICAL -->
          <g id="eyesCrit" style="display:none;">
            <ellipse cx="97" cy="115" rx="12" ry="13" fill="#2b0816"/>
            <ellipse cx="97" cy="116" rx="8" ry="9" fill="#ff4d79"/>
            <circle cx="93" cy="110" r="3.5" fill="#fff"/>
            <ellipse cx="143" cy="115" rx="12" ry="13" fill="#2b0816"/>
            <ellipse cx="143" cy="116" rx="8" ry="9" fill="#ff4d79"/>
            <circle cx="139" cy="110" r="3.5" fill="#fff"/>
            <path d="M83 98 L109 106 M157 98 L131 106" stroke="#ff4d79" stroke-width="3.5" stroke-linecap="round"/>
            <path d="M111 146 Q120 137 129 146 Z" fill="#ff4d79"/>
          </g>
        </svg>
      </div>
      <div class="bubble" id="aSpeech">Pist tertemiz senpai! Uçuşa hazır~ ✨</div>
      <div class="fod-list" id="aFods"></div>
    </aside>
  </div>
</div>
<script>
const escMap = {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"};
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => escMap[c] || c);
let ovMode = "chams", pollBusy = false, sDown = false, lastF = -1, lastReset = 0;

(function(){
  const host = document.getElementById("petals");
  for(let i = 0; i < 16; i++){
    const p = document.createElement("div");
    p.className = "petal";
    p.style.left = (Math.random() * 100).toFixed(1) + "%";
    p.style.animationDuration = (7 + Math.random() * 7).toFixed(1) + "s";
    p.style.animationDelay = (-Math.random() * 10).toFixed(1) + "s";
    host.appendChild(p);
  }
})();

function resetStream(){
  const now = Date.now();
  if(now - lastReset < 1500) return;
  lastReset = now;
  const img = document.getElementById("aStream");
  if(img) img.src = "/stream.mjpg?t=" + now;
}
document.addEventListener("visibilitychange", () => { if(document.visibilityState === "visible") resetStream(); });

async function postCtrl(action, extra){
  const r = await fetch("/api/control", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(Object.assign({action}, extra || {}))});
  return r.json();
}
async function toggleOv(){
  ovMode = ovMode === "chams" ? "box" : "chams";
  document.getElementById("aBtnOv").textContent = ovMode === "chams" ? "Görünüm: Chams" : "Görünüm: Kutu";
  try{ await postCtrl("set_overlay_mode", {mode: ovMode}); }catch(_){}
}
async function calBg(){ try{ await postCtrl("calibrate_bg", {duration: 2.0}); }catch(_){} }
async function takeSnap(){ try{ await fetch("/api/snapshot", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"}); }catch(_){} }

async function poll(){
  if(pollBusy) return;
  pollBusy = true;
  const ctrl = (typeof AbortController !== "undefined") ? new AbortController() : null;
  const tmr = ctrl ? setTimeout(() => ctrl.abort(), 2500) : null;
  const cEl = document.getElementById("aConn");
  try{
    const r = await fetch("/api/status", ctrl ? {signal: ctrl.signal, cache:"no-store"} : {cache:"no-store"});
    if(!r.ok) throw new Error("http");
    const d = await r.json();
    cEl.textContent = "CANLI"; cEl.className = "lamp l-ok";
    const curF = d.frame_idx || 0;
    const img = document.getElementById("aStream");
    if(sDown || (img && img.complete && img.naturalWidth === 0) || (lastF >= 0 && curF < lastF)){
      resetStream(); sDown = false;
    }
    lastF = curF;
    document.getElementById("aFps").textContent = Number(d.fps || 0).toFixed(1);
    document.getElementById("aC7x").textContent = d.c7x_ms > 0 ? Number(d.c7x_ms).toFixed(1) : "-";
    document.getElementById("aLat").textContent = Number(d.latency_ms || 0).toFixed(1);
    const fods = d.confirmed_fod || [];
    document.getElementById("aCnt").textContent = String(fods.length);
    if(typeof d.overlay_mode === "string"){
      ovMode = d.overlay_mode;
      document.getElementById("aBtnOv").textContent = ovMode === "chams" ? "Görünüm: Chams" : "Görünüm: Kutu";
    }
    const st = d.runway_status || "CLEAR";
    const ban = document.getElementById("aBanner");
    const sp = document.getElementById("aSpeech");
    document.getElementById("eyesClear").style.display = st === "CLEAR" ? "" : "none";
    document.getElementById("eyesWarn").style.display = (st === "CAUTION_HIGH" || st === "CAUTION_MODERATE") ? "" : "none";
    document.getElementById("eyesCrit").style.display = st === "CLOSED_CRITICAL" ? "" : "none";
    if(st === "CLOSED_CRITICAL"){
      ban.className = "lamp l-crit"; ban.textContent = "PİST KAPALI!!";
      sp.textContent = `ACİL DURUM! Pistte ${fods.length} yabancı cisim var — kalkış durduruldu!!`;
    }else if(st === "CAUTION_HIGH" || st === "CAUTION_MODERATE"){
      ban.className = "lamp l-warn"; ban.textContent = "DİKKAT · FOD";
      sp.textContent = `Dikkat senpai! ${fods.length} cisim algılandı, hemen kontrol edelim~`;
    }else{
      ban.className = "lamp l-ok"; ban.textContent = "Pist Temiz ✨";
      sp.textContent = (d.bg && d.bg.calibrating) ? "Boş pisti öğreniyorum, kıpırdama~ ✨" : "Pist tertemiz senpai! Uçuşa hazır~ ✨";
    }
    document.getElementById("aFods").innerHTML = fods.length ? fods.map(f => {
      const cls = f.risk_tier === "CRITICAL" ? "crit" : (f.risk_tier === "HIGH" ? "high" : "");
      return `<div class="fod-item ${cls}"><div class="fod-head"><span>${esc(f.class_name)}</span><span>${Number(f.score||0).toFixed(2)}</span></div><div class="fod-meta">Sektör ${esc(f.sector_code)} · ${Number(f.dwell_sec||0).toFixed(1)}s</div></div>`;
    }).join("") : "<div style='grid-column:1/-1;color:#d4b8dc;font-size:12px;padding:10px;'>Aktif FOD yok ✨</div>";
  }catch(_){
    sDown = true; cEl.textContent = "KOPUK"; cEl.className = "lamp l-crit";
  }finally{
    if(tmr) clearTimeout(tmr);
    pollBusy = false;
  }
}
setInterval(poll, 400);
poll();
</script>
</body>
</html>
"""


class AsyncSnapshotWriter:
    def __init__(self, snapshot_dir, max_snapshots, rec_lock, events_ref=None):
        self._dir = Path(snapshot_dir)
        self._max_snapshots = max(1, int(max_snapshots))
        self._rec_lock = rec_lock
        self._events_ref = events_ref
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), 88]
        self._queue = queue.Queue(maxsize=8)
        self._stopped = False
        try:
            existing = sorted(self._dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        except OSError:
            existing = []
        self._saved_files = collections.deque(existing)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, fpath, frame_copy, rec, snapshot_url):
        if self._stopped:
            return False
        try:
            self._queue.put_nowait((fpath, frame_copy, rec, snapshot_url))
            return True
        except queue.Full:
            return False

    def _loop(self):
        while not self._stopped:
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            fpath, frm, rec, snapshot_url = item
            try:
                ok_save = cv2.imwrite(str(fpath), frm, self._params)
                if ok_save:
                    if rec is not None:
                        with self._rec_lock:
                            rec["snapshot_url"] = snapshot_url
                    self._saved_files.append(fpath)
                    while len(self._saved_files) > self._max_snapshots:
                        oldest = self._saved_files.popleft()
                        try:
                            oldest.unlink(missing_ok=True)
                        except OSError:
                            pass
                        if self._events_ref is not None:
                            dead_url = f"/snapshots/{oldest.name}"
                            with self._rec_lock:
                                for ev in self._events_ref:
                                    if ev.get("snapshot_url") == dead_url:
                                        ev["snapshot_url"] = None
            except (OSError, cv2.error):
                pass

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.5)


class AsyncVideoRecorder:
    """Thread-safe non-blocking MP4 recorder for live Web Radar sessions."""

    def __init__(self, video_dir, max_videos=15):
        self.video_dir = Path(video_dir) if video_dir else None
        self.max_videos = max(1, int(max_videos))
        self._lock = threading.Lock()
        self._queue = queue.Queue(maxsize=24)
        self._recording = False
        self._writer = None
        self._writer_file = None
        self._cur_file = None
        self._start_ts = 0.0
        self._frames = 0
        self._fps = 18.0
        self._video_count = 0
        self._stopped = False
        if self.video_dir is not None:
            try:
                self.video_dir.mkdir(parents=True, exist_ok=True)
                self._video_count = sum(1 for _ in self.video_dir.glob("*.mp4"))
            except OSError:
                self.video_dir = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def start(self, fps=18.0):
        if self.video_dir is None:
            return False, "Video dizini yazilabilir degil"
        with self._lock:
            if self._recording:
                return True, self._cur_file
            fname = f"fod_rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            self._cur_file = fname
            self._fps = max(5.0, min(30.0, float(fps or 18.0)))
            self._start_ts = time.monotonic()
            self._frames = 0
            self._recording = True
            return True, fname

    def stop_recording(self):
        with self._lock:
            if not self._recording:
                return None
            self._recording = False
            fname = self._cur_file
        try:
            self._queue.put_nowait(("__CLOSE__", None))
        except queue.Full:
            pass
        return fname

    def submit(self, frame):
        if self._stopped or frame is None:
            return
        with self._lock:
            if not self._recording:
                return
            fname = self._cur_file
            fps = self._fps
        if self._queue.full():
            return
        try:
            self._queue.put_nowait(("FRAME", (frame.copy(), fname, fps)))
        except queue.Full:
            pass

    def _close_writer(self):
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
            self._writer_file = None
            self._prune_old()

    def _prune_old(self):
        if self.video_dir is None:
            return
        try:
            files = sorted(self.video_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
            while len(files) > self.max_videos:
                oldest = files.pop(0)
                oldest.unlink(missing_ok=True)
            with self._lock:
                self._video_count = len(files)
        except OSError:
            pass

    def _loop(self):
        while not self._stopped:
            try:
                kind, payload = self._queue.get(timeout=0.2)
            except queue.Empty:
                if not self._recording and self._writer is not None:
                    self._close_writer()
                continue
            if kind == "__EXIT__":
                break
            if kind == "__CLOSE__":
                self._close_writer()
                continue
            if kind == "FRAME" and payload is not None:
                frm, fname, fps = payload
                if frm is None or not fname:
                    continue
                if self._writer is not None and self._writer_file != fname:
                    self._close_writer()
                if self._writer is None and self.video_dir is not None:
                    fh, fw = frm.shape[:2]
                    fpath = self.video_dir / fname
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    self._writer = cv2.VideoWriter(str(fpath), fourcc, fps, (fw, fh))
                    self._writer_file = fname
                if self._writer is not None and self._writer.isOpened():
                    self._writer.write(frm)
                    with self._lock:
                        if self._cur_file == fname:
                            self._frames += 1
        self._close_writer()

    def list_videos(self):
        if self.video_dir is None or not self.video_dir.exists():
            return []
        items = []
        try:
            files = sorted(self.video_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            for p in files:
                st = p.stat()
                items.append(
                    {
                        "name": p.name,
                        "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
                        "mtime_str": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                        "url": f"/videos/{p.name}",
                    }
                )
            with self._lock:
                self._video_count = len(items)
        except OSError:
            pass
        return items

    def status(self):
        with self._lock:
            rec = self._recording
            dur = (time.monotonic() - self._start_ts) if rec else 0.0
            return {
                "recording": rec,
                "file": self._cur_file if rec else None,
                "duration_sec": round(dur, 1),
                "frames": int(self._frames),
                "video_count": int(self._video_count),
            }

    def close(self):
        if self._stopped:
            return
        self._recording = False
        self._stopped = True
        try:
            self._queue.put_nowait(("__EXIT__", None))
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)


class IncidentManager:
    def __init__(self, snapshot_dir="/tmp/ergene-fod-snapshots", max_events=60, max_snapshots=40):
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.max_events = int(max_events)
        self.max_snapshots = int(max_snapshots)
        self.max_tracks = max(200, self.max_events * 4)
        self.events = collections.deque(maxlen=self.max_events)
        self.by_track = collections.OrderedDict()
        self.next_event_id = 1
        self._rec_lock = threading.Lock()
        self._snap_writer = None
        if self.snapshot_dir is not None:
            try:
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
                self._snap_writer = AsyncSnapshotWriter(
                    self.snapshot_dir, self.max_snapshots, self._rec_lock, events_ref=self.events
                )
            except OSError:
                self.snapshot_dir = None

    def update(self, confirmed_tracks, classes, frame_wh, frame, imu_shaking=False):
        active_sectors = {}
        telemetry_list = []
        tier_rank = {"CRITICAL": 3, "HIGH": 2, "MODERATE": 1}

        for trk in confirmed_tracks:
            tid = int(trk["track_id"])
            cname = resolve_class_name(classes, trk["class_id"])
            tier = get_risk_tier(cname)
            sec_code, sec_label, _ = compute_sector(trk["box"], frame_wh)
            prev_tier = active_sectors.get(sec_code)
            if prev_tier is None or tier_rank[tier] > tier_rank[prev_tier]:
                active_sectors[sec_code] = tier

            with self._rec_lock:
                rec = self.by_track.get(tid)
                if rec is None:
                    rec = {
                        "event_id": self.next_event_id,
                        "track_id": tid,
                        "time_str": time.strftime("%H:%M:%S"),
                        "class_name": cname,
                        "risk_tier": tier,
                        "sector": f"{sec_code} ({sec_label})",
                        "sector_code": sec_code,
                        "score": round(float(trk["score"]), 3),
                        "dwell_sec": float(trk["dwell_sec"]),
                        "state": trk["state"],
                        "snapshot_url": None,
                    }
                    self.next_event_id += 1
                    self.by_track[tid] = rec
                    while len(self.by_track) > self.max_tracks:
                        self.by_track.popitem(last=False)
                    self.events.appendleft(rec)
                else:
                    rec["class_name"] = cname
                    rec["risk_tier"] = tier
                    rec["sector"] = f"{sec_code} ({sec_label})"
                    rec["sector_code"] = sec_code
                    rec["score"] = round(float(trk["score"]), 3)
                    rec["dwell_sec"] = float(trk["dwell_sec"])
                    rec["state"] = trk["state"]
                    self.by_track.move_to_end(tid)

            # Save automatic evidence snapshot for all confirmed FOD tiers (not just CRITICAL/HIGH)
            if (
                self._snap_writer is not None
                and not imu_shaking
                and not trk.get("snapshot_saved")
            ):
                fname = f"fod_id{tid}_{int(time.time())}.jpg"
                fpath = self.snapshot_dir / fname
                if self._snap_writer.submit(fpath, frame.copy(), rec, f"/snapshots/{fname}"):
                    trk["snapshot_saved"] = True

            telemetry_list.append(
                {
                    "track_id": tid,
                    "class_name": cname,
                    "risk_tier": tier,
                    "sector": f"{sec_code} ({sec_label})",
                    "sector_code": sec_code,
                    "state": trk["state"],
                    "score": round(float(trk["score"]), 3),
                    "dwell_sec": float(trk["dwell_sec"]),
                    "box": [round(float(v), 1) for v in trk["box"]],
                    "frame_wh": [int(frame_wh[0]), int(frame_wh[1])],
                    "snapshot_url": rec.get("snapshot_url"),
                }
            )

        return telemetry_list, active_sectors

    def capture_manual_snapshot(self, frame):
        if self._snap_writer is None or frame is None:
            return None
        now = time.time()
        fname = f"manual_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}_{int((now % 1.0) * 1000):03d}.jpg"
        fpath = self.snapshot_dir / fname
        snap_url = f"/snapshots/{fname}"
        with self._rec_lock:
            rec = {
                "event_id": self.next_event_id,
                "track_id": 0,
                "time_str": time.strftime("%H:%M:%S"),
                "class_name": "ManuelKayit",
                "risk_tier": "INFO",
                "sector": "TUM PIST",
                "sector_code": "ALL",
                "score": 1.0,
                "dwell_sec": 0.0,
                "state": "SNAPSHOT",
                "snapshot_url": None,
            }
            self.next_event_id += 1
            self.events.appendleft(rec)
        if self._snap_writer.submit(fpath, frame.copy(), rec, snap_url):
            return snap_url
        return None

    def clear_events(self):
        with self._rec_lock:
            self.events.clear()
            self.by_track.clear()

    def export_csv(self):
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["event_id", "time", "track_id", "class_name", "risk_tier", "sector", "score", "dwell_sec", "state", "snapshot_url"])
        for e in self.snapshot_events():
            writer.writerow([
                e.get("event_id", ""),
                e.get("time_str", ""),
                e.get("track_id", ""),
                e.get("class_name", ""),
                e.get("risk_tier", ""),
                e.get("sector", ""),
                e.get("score", ""),
                e.get("dwell_sec", ""),
                e.get("state", ""),
                e.get("snapshot_url", "") or "",
            ])
        return buf.getvalue().encode("utf-8-sig")

    def snapshot_events(self):
        with self._rec_lock:
            return [dict(e) for e in self.events]

    def stop(self):
        if self._snap_writer is not None:
            self._snap_writer.stop()


class AsyncJpegEncoder:
    def __init__(self, web_state, quality=88, max_stream_width=1280):
        self._state = web_state
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        self._max_w = int(max_stream_width)
        self._cond = threading.Condition()
        self._pending_frame = None
        self._pending_idx = -1
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame, frame_idx):
        with self._cond:
            self._pending_frame = frame
            self._pending_idx = frame_idx
            self._cond.notify()

    def _loop(self):
        last_encoded = -1
        while not self._stopped:
            with self._cond:
                while not self._stopped and self._pending_idx == last_encoded:
                    self._cond.wait(timeout=0.2)
                if self._stopped:
                    break
                frm = self._pending_frame
                idx = self._pending_idx
                self._pending_frame = None
            if frm is None:
                continue
            last_encoded = idx
            fh, fw = frm.shape[:2]
            if self._max_w > 0 and fw > self._max_w:
                nh = max(1, int(round(fh * (self._max_w / float(fw)))))
                enc_src = cv2.resize(frm, (self._max_w, nh), interpolation=cv2.INTER_LINEAR)
            else:
                enc_src = frm
            ok_jpg, jpg_buf = cv2.imencode(".jpg", enc_src, self._params)
            if ok_jpg:
                jpg_bytes = jpg_buf.tobytes()
                with self._state["cond"]:
                    self._state["jpeg"] = jpg_bytes
                    self._state["jpeg_idx"] = idx
                    self._state["cond"].notify_all()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._pending_frame = None
            self._cond.notify_all()
        self._thread.join(timeout=1.0)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False


def start_web_server(port, state):
    _sock_errors = (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError)

    class RadarHandler(BaseHTTPRequestHandler):
        timeout = 3.0

        def log_message(self, format, *args):
            return

        def _send_bytes(self, code, content_type, body, cache_control=None, extra_headers=None):
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                if cache_control:
                    self.send_header("Cache-Control", cache_control)
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except _sock_errors:
                pass

        def _read_json_body(self):
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 65536:
                    return {}
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def do_POST(self):
            req_path = self.path.split("?", 1)[0]
            handler = state.get("control_handler")
            body = self._read_json_body()
            if handler is None:
                self._send_bytes(501, "application/json", b'{"ok":false,"error":"control_handler_yok"}')
                return
            try:
                if req_path == "/api/control":
                    res = handler(body.get("action", ""), body)
                elif req_path == "/api/snapshot":
                    res = handler("snapshot", body)
                elif req_path == "/api/record/start":
                    res = handler("record_start", body)
                elif req_path == "/api/record/stop":
                    res = handler("record_stop", body)
                else:
                    self._send_bytes(404, "application/json", b'{"ok":false,"error":"not_found"}')
                    return
                payload = json.dumps(res if isinstance(res, dict) else {"ok": True}, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
            except Exception as exc:
                err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                self._send_bytes(500, "application/json; charset=utf-8", err, cache_control="no-store")

        def do_GET(self):
            req_path = self.path.split("?", 1)[0]
            if req_path == "/" or req_path == "/index.html":
                self._send_bytes(200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return

            if req_path == "/calibrate":
                self._send_bytes(200, "text/html; charset=utf-8", CALIBRATE_HTML.encode("utf-8"))
                return

            if req_path in ("/anime", "/kawaii"):
                self._send_bytes(200, "text/html; charset=utf-8", ANIME_HTML.encode("utf-8"))
                return

            if req_path == "/api/raw_frame.jpg":
                getter = state.get("raw_frame_getter")
                raw_jpg = getter() if callable(getter) else None
                if raw_jpg is None:
                    self._send_bytes(503, "text/plain", b"Henuz ham kare yok", cache_control="no-store")
                    return
                self._send_bytes(200, "image/jpeg", raw_jpg, cache_control="no-store")
                return

            if req_path == "/api/status":
                with state["lock"]:
                    payload = json.dumps(state["status"], ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path == "/api/events":
                with state["lock"]:
                    payload = json.dumps(state["events"], ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path == "/api/export.json":
                with state["lock"]:
                    payload = json.dumps(state["events"], ensure_ascii=False, indent=2).encode("utf-8")
                self._send_bytes(
                    200,
                    "application/json; charset=utf-8",
                    payload,
                    cache_control="no-store",
                    extra_headers={"Content-Disposition": 'attachment; filename="ergene_fod_events.json"'},
                )
                return

            if req_path == "/api/export.csv":
                exporter = state.get("csv_exporter")
                payload = exporter() if callable(exporter) else b""
                self._send_bytes(
                    200,
                    "text/csv; charset=utf-8",
                    payload,
                    cache_control="no-store",
                    extra_headers={"Content-Disposition": 'attachment; filename="ergene_fod_events.csv"'},
                )
                return

            if req_path == "/api/videos":
                lister = state.get("video_lister")
                vids = lister() if callable(lister) else []
                payload = json.dumps(vids, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path.startswith("/snapshots/"):
                fname = req_path[len("/snapshots/"):]
                snap_dir = state.get("snapshot_dir")
                if snap_dir and fname == Path(fname).name and fname.endswith(".jpg"):
                    fpath = Path(snap_dir) / fname
                    try:
                        data = fpath.read_bytes()
                        self._send_bytes(200, "image/jpeg", data, cache_control="no-store")
                        return
                    except OSError:
                        pass
                try:
                    self.send_response(404)
                    self.end_headers()
                except _sock_errors:
                    pass
                return

            if req_path.startswith("/videos/"):
                fname = req_path[len("/videos/"):]
                vid_dir = state.get("video_dir")
                if vid_dir and fname == Path(fname).name and fname.endswith(".mp4"):
                    fpath = Path(vid_dir) / fname
                    try:
                        fsize = fpath.stat().st_size
                        with fpath.open("rb") as fobj:
                            self.connection.settimeout(30.0)
                            self.send_response(200)
                            self.send_header("Content-Type", "video/mp4")
                            self.send_header("Content-Length", str(fsize))
                            self.send_header("Cache-Control", "no-store")
                            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                            self.end_headers()
                            while True:
                                chunk = fobj.read(65536)
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                            self.wfile.flush()
                        return
                    except (OSError, *_sock_errors):
                        return
                try:
                    self.send_response(404)
                    self.end_headers()
                except _sock_errors:
                    pass
                return

            if req_path == "/stream.mjpg":
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.connection.settimeout(5.0)
                except OSError:
                    pass
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                except _sock_errors:
                    return
                with state["cond"]:
                    state["stream_clients"] += 1
                try:
                    last_idx = -1
                    while state["running"]:
                        with state["cond"]:
                            while state["running"] and state["jpeg_idx"] == last_idx:
                                state["cond"].wait(timeout=0.3)
                            if not state["running"]:
                                break
                            jpg = state["jpeg"]
                            cur_idx = state["jpeg_idx"]
                        if jpg is not None and cur_idx != last_idx:
                            last_idx = cur_idx
                            header = (
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                            )
                            self.wfile.write(header)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                except _sock_errors:
                    return
                finally:
                    with state["cond"]:
                        state["stream_clients"] = max(0, state["stream_clients"] - 1)
                return

            try:
                self.send_response(404)
                self.end_headers()
            except _sock_errors:
                pass

    server = ThreadedHTTPServer(("0.0.0.0", int(port)), RadarHandler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Canli FOD Web Radar aktif: http://0.0.0.0:{actual_port}")
    return server, actual_port
