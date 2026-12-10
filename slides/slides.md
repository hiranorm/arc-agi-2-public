---
theme: seriph
title: ARC-AGI-2 振り返り
info: Kaggle「ARC Prize 2026 - ARC-AGI-2」銀メダルの振り返り
colorSchema: dark
layout: cover
class: text-left
transition: slide-left
mdc: true
fonts:
  sans: Hiragino Sans
  provider: none
---

<div class="mute text-sm tracking-widest mb-4">KAGGLE · ARC PRIZE 2026 — ARC-AGI-2</div>

# ARC-AGI-2 振り返り

<div class="text-xl mute mt-2">効いたこと・効かなかったこと・上位との差</div>

<div class="mt-10">
  <span class="chip"><carbon-trophy class="inline mr-1" />銀メダル</span>
  <span class="chip">public 50.56・69 位</span>
  <span class="chip">private 40.83・93 位 / 3,543</span>
</div>

---

# コンペの仕組み

数組の例から規則を見つけ、出力グリッドを当てる

<div class="grid grid-cols-3 gap-5 mt-6">
<div class="card">
  <div class="ttl"><carbon-grid class="text-teal-300" />課題</div>
  <div class="sub">ARC-AGI-2 の抽象推論タスク。train の入出力の例から規則を見つけ、test 入力の出力を当てる。1 出力に 2 回まで答えられる</div>
</div>
<div class="card">
  <div class="ttl"><carbon-chip class="text-teal-300" />採点</div>
  <div class="sub">notebook を Kaggle の <b>L4 × 4</b>・internet off で実行。hidden <b>240 タスク（public 120 ＋ private 120）を 1 回の 12h の実行</b>で解く → public と private は同じ実行で付く</div>
</div>
<div class="card">
  <div class="ttl"><carbon-time class="text-amber-300" />制約</div>
  <div class="sub">1 タスク ≒ <b>0.833pt</b><br>採点に 18〜26 時間・<b>1 日 1 本</b><br>final は 2 本。締切前に返った提出だけ選べる</div>
</div>
</div>

---

# 結果

private 93 位・銀。金線まで −37.50pt（≈ 45 タスク）

<div class="grid grid-cols-2 gap-8 mt-4">
<div>

| final | public | private |
|---|---|---|
| **exp157 v2**（採用） | 50.56 | **40.83** |
| exp127 | 44.86 | 37.92 |
| 参考: exp161（選ばず） | 40.28 | 46.25 |

<div class="mute text-sm mt-3">public 69 位 → private 93 位（−9.73pt）</div>

</div>
<div>

| メダル線（private） | 点 | 順位 |
|---|---|---|
| 金 | 78.33 | 17 位まで |
| 銀 | 27.50 | 177 位まで |
| 銅 | 25.42 | 354 位まで |

<div class="mute text-sm mt-3">1〜3 位: 91.25 / 90.00 / 87.22。上位 30 のうち 29 は動かず、中位の NVARC 系が中央値 −8pt</div>

</div>
</div>

---

# 最終解法（exp157 v2）

Qwen3.8-27B に、出力グリッドを直接答えさせる「直答」を積み上げた

<div class="grid grid-cols-2 gap-8 mt-4 compact">
<div>

| 部品 | 中身 |
|---|---|
| モデル | Qwen3.8-27B 公式 FP8・vLLM 0.32 |
| 解き方 | **直答**（思考 xhigh・上限 61k） |
| 足す情報 | lbl（サイズの列）＋ **事実のブロック** |
| 回収 | rescue・fill |
| 学習 | DeepSeek-V4.1-Flash の解答 275 本で LoRA → **FP8 に焼き込み** |
| 速さ | MTP 2・A ＋ NCCL_BUFFSIZE・見捨て 11.80h |

</div>
<div class="flex flex-col gap-3">
  <div class="card"><div class="ttl"><span class="text-teal-300">1</span>CPU が盤面の事実を数える</div><div class="sub">色ごとのセル数・同色の物体・train で変わるセル</div></div>
  <div class="card"><div class="ttl"><span class="text-teal-300">2</span>27B が考えてグリッドを書く</div></div>
  <div class="card c-mid"><div class="ttl"><span class="text-amber-300">3</span>書き切れない試行は続きで回収</div></div>
  <div class="card"><div class="ttl"><span class="text-teal-300">4</span>12h を 11.80h まで使い切る</div></div>
</div>
</div>

---

# 経緯

本格参加は締切の 1 か月前。最後の 1 週間は蒸留と速さに使った

<div class="tl tl5">
  <div class="card step">
    <div class="date">10-02</div>
    <div class="ttl mt-1">NVARC ＋ 27B の hybrid</div>
    <div class="score mute">30.56 / 21.67</div>
    <div class="note">差が読めず単体へ</div>
  </div>
  <div class="card step">
    <div class="date">10-11</div>
    <div class="ttl mt-1">直答を土台に</div>
    <div class="score">24.72 / 18.61</div>
    <div class="note">ゲーム 16.11・1 回書き 14.86 より上</div>
  </div>
  <div class="card step c-good">
    <div class="date">10-16</div>
    <div class="ttl mt-1">事実のブロック</div>
    <div class="score good">35.83 / 29.03</div>
    <div class="note">両方で線の外は これだけ</div>
  </div>
  <div class="card step c-mid">
    <div class="date">10-26</div>
    <div class="ttl mt-1">DeepSeek で蒸留</div>
    <div class="score" style="color: var(--c-accent-2)">44.86 / 37.92</div>
    <div class="note">10-23 に Flash-Next を閉じた</div>
  </div>
  <div class="card step c-mid">
    <div class="date">11-01</div>
    <div class="ttl mt-1">焼き込み・速さ</div>
    <div class="score" style="color: var(--c-accent-2)">50.56 / 40.83</div>
    <div class="note">final の 1 本目</div>
  </div>
</div>

<div class="callout">締切後（11-05）、10 位の公開 notebook を差分なしで: 79.31 / <b>89.17</b>（public / private）</div>

---

# 提出ごとの public と private

10-02〜締切の自作 32 本と、締切後の 1 本

<div class="chart"><svg viewBox="0 0 900 330" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:inherit"><rect x="44.0" y="26" width="222.4" height="252" fill="rgba(148,163,184,0.06)"/><text x="155.2" y="296" fill="#94a3b8" style="font-size:12px" text-anchor="middle">27B 単体・hybrid・ゲーム</text><text x="155.2" y="312" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-02〜</text><rect x="266.4" y="26" width="222.4" height="252" fill="rgba(94,234,212,0.07)"/><text x="377.5" y="296" fill="#94a3b8" style="font-size:12px" text-anchor="middle">直答に足す</text><text x="377.5" y="312" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-11〜</text><rect x="488.7" y="26" width="148.2" height="252" fill="rgba(148,163,184,0.06)"/><text x="562.8" y="296" fill="#94a3b8" style="font-size:12px" text-anchor="middle">exp068 の派生</text><text x="562.8" y="312" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-20〜</text><rect x="636.9" y="26" width="123.5" height="252" fill="rgba(94,234,212,0.07)"/><text x="698.7" y="296" fill="#94a3b8" style="font-size:12px" text-anchor="middle">蒸留 adapter</text><text x="698.7" y="312" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-26〜</text><rect x="760.5" y="26" width="74.1" height="252" fill="rgba(148,163,184,0.06)"/><text x="797.5" y="296" fill="#94a3b8" style="font-size:12px" text-anchor="middle">速さ</text><text x="797.5" y="312" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-31〜</text><rect x="859.3" y="26" width="24.7" height="252" fill="rgba(251,191,36,0.08)"/><text x="871.6" y="296" fill="#94a3b8" style="font-size:12px" text-anchor="middle">late</text><line x1="44" x2="884" y1="278.0" y2="278.0" stroke="rgba(148,163,184,0.18)"/><text x="36" y="282.0" fill="#94a3b8" style="font-size:11px" text-anchor="end">0</text><line x1="44" x2="884" y1="227.6" y2="227.6" stroke="rgba(148,163,184,0.18)"/><text x="36" y="231.6" fill="#94a3b8" style="font-size:11px" text-anchor="end">20</text><line x1="44" x2="884" y1="177.2" y2="177.2" stroke="rgba(148,163,184,0.18)"/><text x="36" y="181.2" fill="#94a3b8" style="font-size:11px" text-anchor="end">40</text><line x1="44" x2="884" y1="126.8" y2="126.8" stroke="rgba(148,163,184,0.18)"/><text x="36" y="130.8" fill="#94a3b8" style="font-size:11px" text-anchor="end">60</text><line x1="44" x2="884" y1="76.4" y2="76.4" stroke="rgba(148,163,184,0.18)"/><text x="36" y="80.4" fill="#94a3b8" style="font-size:11px" text-anchor="end">80</text><line x1="44" x2="884" y1="26.0" y2="26.0" stroke="rgba(148,163,184,0.18)"/><text x="36" y="30.0" fill="#94a3b8" style="font-size:11px" text-anchor="end">100</text><line x1="44" x2="884" y1="80.6" y2="80.6" stroke="#fde68a" stroke-dasharray="6 5" stroke-width="1.4" opacity="0.8"/><text x="50" y="75.6" fill="#fde68a" style="font-size:12px">金線 78.33（private）</text><line x1="44" x2="884" y1="208.7" y2="208.7" stroke="#cbd5e1" stroke-dasharray="6 5" stroke-width="1.4" opacity="0.8"/><text x="828.6" y="224.7" fill="#cbd5e1" style="font-size:12px" text-anchor="end">銀線 27.50（private）</text><polyline points="56.4,206.3 81.1,262.6 105.8,201.0 130.5,207.3 155.2,237.4 179.9,202.8 204.6,240.2 229.3,233.9 254.0,240.6 278.7,215.7 303.4,224.1 328.1,207.0 352.8,201.7 377.5,208.3 402.2,187.7 426.9,173.7 451.6,179.6 476.4,173.0 501.1,196.5 525.8,192.2 550.5,185.9 575.2,183.1 599.9,185.9 624.6,180.7 649.3,165.0 674.0,166.0 698.7,177.9 723.4,170.9 748.1,188.1 772.8,178.9 797.5,150.6 822.2,176.5" fill="none" stroke="#5eead4" stroke-width="2.2" stroke-linejoin="round"/><circle cx="56.4" cy="206.3" r="3.2" fill="#5eead4"/><circle cx="81.1" cy="262.6" r="3.2" fill="#5eead4"/><circle cx="105.8" cy="201.0" r="3.2" fill="#5eead4"/><circle cx="130.5" cy="207.3" r="3.2" fill="#5eead4"/><circle cx="155.2" cy="237.4" r="3.2" fill="#5eead4"/><circle cx="179.9" cy="202.8" r="3.2" fill="#5eead4"/><circle cx="204.6" cy="240.2" r="3.2" fill="#5eead4"/><circle cx="229.3" cy="233.9" r="3.2" fill="#5eead4"/><circle cx="254.0" cy="240.6" r="3.2" fill="#5eead4"/><circle cx="278.7" cy="215.7" r="3.2" fill="#5eead4"/><circle cx="303.4" cy="224.1" r="3.2" fill="#5eead4"/><circle cx="328.1" cy="207.0" r="3.2" fill="#5eead4"/><circle cx="352.8" cy="201.7" r="3.2" fill="#5eead4"/><circle cx="377.5" cy="208.3" r="3.2" fill="#5eead4"/><circle cx="402.2" cy="187.7" r="3.2" fill="#5eead4"/><circle cx="426.9" cy="173.7" r="3.2" fill="#5eead4"/><circle cx="451.6" cy="179.6" r="3.2" fill="#5eead4"/><circle cx="476.4" cy="173.0" r="3.2" fill="#5eead4"/><circle cx="501.1" cy="196.5" r="3.2" fill="#5eead4"/><circle cx="525.8" cy="192.2" r="3.2" fill="#5eead4"/><circle cx="550.5" cy="185.9" r="3.2" fill="#5eead4"/><circle cx="575.2" cy="183.1" r="3.2" fill="#5eead4"/><circle cx="599.9" cy="185.9" r="3.2" fill="#5eead4"/><circle cx="624.6" cy="180.7" r="3.2" fill="#5eead4"/><circle cx="649.3" cy="165.0" r="3.2" fill="#5eead4"/><circle cx="674.0" cy="166.0" r="3.2" fill="#5eead4"/><circle cx="698.7" cy="177.9" r="3.2" fill="#5eead4"/><circle cx="723.4" cy="170.9" r="3.2" fill="#5eead4"/><circle cx="748.1" cy="188.1" r="3.2" fill="#5eead4"/><circle cx="772.8" cy="178.9" r="3.2" fill="#5eead4"/><circle cx="797.5" cy="150.6" r="3.2" fill="#5eead4"/><circle cx="822.2" cy="176.5" r="3.2" fill="#5eead4"/><circle cx="871.6" cy="78.1" r="5" fill="#5eead4"/><polyline points="56.4,211.1 81.1,254.9 105.8,223.4 130.5,210.8 155.2,233.9 179.9,216.1 204.6,241.3 229.3,222.4 254.0,239.1 278.7,231.1 303.4,229.7 328.1,224.8 352.8,216.7 377.5,231.5 402.2,204.8 426.9,202.0 451.6,182.8 476.4,196.8 501.1,184.2 525.8,187.4 550.5,188.1 575.2,199.6 599.9,190.9 624.6,201.7 649.3,182.4 674.0,204.1 698.7,195.4 723.4,193.3 748.1,182.8 772.8,176.8 797.5,175.1 822.2,161.4" fill="none" stroke="#fbbf24" stroke-width="2.2" stroke-linejoin="round"/><circle cx="56.4" cy="211.1" r="3.2" fill="#fbbf24"/><circle cx="81.1" cy="254.9" r="3.2" fill="#fbbf24"/><circle cx="105.8" cy="223.4" r="3.2" fill="#fbbf24"/><circle cx="130.5" cy="210.8" r="3.2" fill="#fbbf24"/><circle cx="155.2" cy="233.9" r="3.2" fill="#fbbf24"/><circle cx="179.9" cy="216.1" r="3.2" fill="#fbbf24"/><circle cx="204.6" cy="241.3" r="3.2" fill="#fbbf24"/><circle cx="229.3" cy="222.4" r="3.2" fill="#fbbf24"/><circle cx="254.0" cy="239.1" r="3.2" fill="#fbbf24"/><circle cx="278.7" cy="231.1" r="3.2" fill="#fbbf24"/><circle cx="303.4" cy="229.7" r="3.2" fill="#fbbf24"/><circle cx="328.1" cy="224.8" r="3.2" fill="#fbbf24"/><circle cx="352.8" cy="216.7" r="3.2" fill="#fbbf24"/><circle cx="377.5" cy="231.5" r="3.2" fill="#fbbf24"/><circle cx="402.2" cy="204.8" r="3.2" fill="#fbbf24"/><circle cx="426.9" cy="202.0" r="3.2" fill="#fbbf24"/><circle cx="451.6" cy="182.8" r="3.2" fill="#fbbf24"/><circle cx="476.4" cy="196.8" r="3.2" fill="#fbbf24"/><circle cx="501.1" cy="184.2" r="3.2" fill="#fbbf24"/><circle cx="525.8" cy="187.4" r="3.2" fill="#fbbf24"/><circle cx="550.5" cy="188.1" r="3.2" fill="#fbbf24"/><circle cx="575.2" cy="199.6" r="3.2" fill="#fbbf24"/><circle cx="599.9" cy="190.9" r="3.2" fill="#fbbf24"/><circle cx="624.6" cy="201.7" r="3.2" fill="#fbbf24"/><circle cx="649.3" cy="182.4" r="3.2" fill="#fbbf24"/><circle cx="674.0" cy="204.1" r="3.2" fill="#fbbf24"/><circle cx="698.7" cy="195.4" r="3.2" fill="#fbbf24"/><circle cx="723.4" cy="193.3" r="3.2" fill="#fbbf24"/><circle cx="748.1" cy="182.8" r="3.2" fill="#fbbf24"/><circle cx="772.8" cy="176.8" r="3.2" fill="#fbbf24"/><circle cx="797.5" cy="175.1" r="3.2" fill="#fbbf24"/><circle cx="822.2" cy="161.4" r="3.2" fill="#fbbf24"/><circle cx="871.6" cy="53.3" r="5" fill="#fbbf24"/><text x="402.2" y="177.7" fill="#e2e8f0" style="font-size:12px;font-weight:700" text-anchor="middle">exp058</text><text x="797.5" y="140.6" fill="#e2e8f0" style="font-size:12px;font-weight:700" text-anchor="middle">exp157 v2</text><text x="822.2" y="196.5" fill="#e2e8f0" style="font-size:12px;font-weight:700" text-anchor="middle">exp161</text><text x="867.6" y="43.3" fill="#e2e8f0" style="font-size:12px;font-weight:700" text-anchor="end">exp162 89.17</text><circle cx="710" cy="12" r="5" fill="#5eead4"/><text x="720" y="16" fill="#e2e8f0" style="font-size:12px">public</text><circle cx="780" cy="12" r="5" fill="#fbbf24"/><text x="790" y="16" fill="#e2e8f0" style="font-size:12px">private</text></svg></div>

<div class="mute text-sm">局面の平均（public / private）: 20.73 / 19.80 → 32.24 / 25.65 → 35.95 / 34.14 → 41.44 / 34.28 → 43.38 / 42.41</div>

---

# 金線は 5 日で 15pt 跳ねた

public の金線と、自分の public（LB 上の最高）

<div class="chart"><svg viewBox="0 0 900 300" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:inherit"><line x1="44" x2="750" y1="264.0" y2="264.0" stroke="rgba(148,163,184,0.18)"/><text x="36" y="268.0" fill="#94a3b8" style="font-size:11px" text-anchor="end">0</text><line x1="44" x2="750" y1="183.3" y2="183.3" stroke="rgba(148,163,184,0.18)"/><text x="36" y="187.3" fill="#94a3b8" style="font-size:11px" text-anchor="end">30</text><line x1="44" x2="750" y1="102.7" y2="102.7" stroke="rgba(148,163,184,0.18)"/><text x="36" y="106.7" fill="#94a3b8" style="font-size:11px" text-anchor="end">60</text><line x1="44" x2="750" y1="22.0" y2="22.0" stroke="rgba(148,163,184,0.18)"/><text x="36" y="26.0" fill="#94a3b8" style="font-size:11px" text-anchor="end">90</text><text x="64.8" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-01</text><text x="127.1" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-04</text><text x="272.4" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-11</text><text x="376.2" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-16</text><text x="500.8" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-22</text><text x="625.4" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">10-28</text><text x="729.2" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">最終</text><polyline points="64.8,172.9 127.1,168.0 272.4,151.6 376.2,110.5 500.8,85.1 604.6,77.3 625.4,76.5" fill="none" stroke="#fde68a" stroke-width="2.4"/><polyline points="64.8,181.8 127.1,181.8 272.4,181.8 376.2,167.7 500.8,152.0 604.6,143.4 625.4,143.4 729.2,128.0" fill="none" stroke="#5eead4" stroke-width="2.4"/><circle cx="64.8" cy="172.9" r="3.6" fill="#fde68a"/><circle cx="64.8" cy="181.8" r="3.6" fill="#5eead4"/><circle cx="127.1" cy="168.0" r="3.6" fill="#fde68a"/><circle cx="127.1" cy="181.8" r="3.6" fill="#5eead4"/><circle cx="272.4" cy="151.6" r="3.6" fill="#fde68a"/><circle cx="272.4" cy="181.8" r="3.6" fill="#5eead4"/><circle cx="376.2" cy="110.5" r="3.6" fill="#fde68a"/><circle cx="376.2" cy="167.7" r="3.6" fill="#5eead4"/><circle cx="500.8" cy="85.1" r="3.6" fill="#fde68a"/><circle cx="500.8" cy="152.0" r="3.6" fill="#5eead4"/><circle cx="604.6" cy="77.3" r="3.6" fill="#fde68a"/><circle cx="604.6" cy="143.4" r="3.6" fill="#5eead4"/><circle cx="625.4" cy="76.5" r="3.6" fill="#fde68a"/><circle cx="625.4" cy="143.4" r="3.6" fill="#5eead4"/><circle cx="729.2" cy="128.0" r="3.6" fill="#5eead4"/><text x="279.4" y="169.6" fill="#fde68a" style="font-size:12px;font-weight:700" text-anchor="start">41.81</text><text x="369.2" y="102.5" fill="#fde68a" style="font-size:12px;font-weight:700" text-anchor="end">57.08</text><text x="632.4" y="69.5" fill="#fde68a" style="font-size:12px;font-weight:700" text-anchor="start">69.72</text><text x="729.2" y="118.0" fill="#5eead4" style="font-size:12px;font-weight:700" text-anchor="middle">50.56</text><line x1="762" x2="762" y1="22" y2="264" stroke="rgba(148,163,184,0.18)"/><text x="820" y="288" fill="#94a3b8" style="font-size:11px" text-anchor="middle">private（最終）</text><line x1="780" x2="798" y1="53.4" y2="53.4" stroke="#fde68a" stroke-width="3"/><text x="804" y="57.4" fill="#fde68a" style="font-size:12px;font-weight:700">金線 78.33</text><line x1="780" x2="798" y1="154.2" y2="154.2" stroke="#5eead4" stroke-width="3"/><text x="804" y="158.2" fill="#5eead4" style="font-size:12px;font-weight:700">自分 40.83</text><line x1="780" x2="798" y1="190.1" y2="190.1" stroke="#cbd5e1" stroke-width="3"/><text x="804" y="194.1" fill="#cbd5e1" style="font-size:12px;font-weight:700">銀線 27.50</text><circle cx="54" cy="10" r="5" fill="#fde68a"/><text x="64" y="14" fill="#e2e8f0" style="font-size:12px">金線（public）</text><circle cx="174" cy="10" r="5" fill="#5eead4"/><text x="184" y="14" fill="#e2e8f0" style="font-size:12px">自分の public（LB 上の最高）</text></svg></div>

<div class="callout">10-11 の 41.81 → 10-16 の 57.08。この間、私たちは直答に手を足していた</div>

---
layout: section
---

# <carbon-checkmark-filled class="inline text-emerald-400" /> 効いたこと

---

# 効いたこと

1 本対 1 本の線は public 8.3pt・private 9.1pt。両方で越えた自作の手は 1 つ

<div class="grid grid-cols-2 gap-4 mt-4">
<div class="card c-good">
  <div class="ttl"><carbon-data-structured class="good" />事実のブロック（exp058）</div>
  <div class="sub">+7.91 / +9.24 → <b>両方で線の外</b>。数えるのを CPU に任せる。ただし事実の中身とプロンプトの長さは未分離</div>
</div>
<div class="card c-mid">
  <div class="ttl"><carbon-model class="text-amber-300" />蒸留 adapter の経路（8 本を群で）</div>
  <div class="sub">+1.61 / <b>+6.45</b>（線 4.0 / 4.4）→ private のみ。1 本ずつでは全部「区別できない」</div>
</div>
<div class="card c-mid">
  <div class="ttl"><carbon-direction-fork class="text-amber-300" />系統の切り替え</div>
  <div class="sub">ゲーム・1 回書き xhigh・直答で +8.6〜+10.0（public）。private は +1.1〜+8.3 で public のみ</div>
</div>
<div class="card c-bad">
  <div class="ttl"><carbon-warning-alt class="bad" />速さの仕上げ（exp157 v2）</div>
  <div class="sub">50.56 の原因（焼き込み・見捨て・A ＋ BUFFSIZE・揺れ）は未分離。同じ経路の exp161 は 40.28</div>
</div>
</div>

---
layout: section
---

# <carbon-close-filled class="inline text-red-400" /> 区別できなかったこと

---

# 区別できなかったこと

ほとんどが「効かなかった」ではなく「LB では読めなかった」

<div class="grid grid-cols-5 gap-6 mt-2">
<div class="col-span-3 compact">

| 打ち手 | 差（public / private） |
|---|---|
| hybrid v0 / v1（NVARC ＋ 27B） | −0.41 / +0.67・+0.14 / +1.08 |
| MTP 2 | +1.12 / +3.13 |
| lbl（サイズの列） | +2.36 / −0.63 |
| rescue | −0.55 / −2.64 |
| fill（exp068 ×3） | +4.73 / +1.85 |
| adapter を sft128 / 132 / 138 に | −6.81〜+3.88 / −1.57〜+4.17 |
| vLLM 0.30 → 0.32 | +2.78 / +0.83 |

</div>
<div class="col-span-2 flex flex-col justify-center">
  <div class="card c-bad">
    <div class="ttl"><carbon-renew class="bad" />exp068 の派生 6 本</div>
    <div class="sub">public 平均 <b>36.02</b>（exp068 ×3 は 40.56）→「全部下」と捨てた<br>private 平均 <b>35.39</b>（exp068 ×3 は 30.88）→ <b>6 本とも上</b></div>
  </div>
</div>
</div>

---
layout: section
---

# <carbon-chart-line-data class="inline text-teal-300" /> 測定の問題

---

# 最大の問題：揺れが見積もりの 2 倍あった

1 本の SD の見積もりの変遷（public）

<div class="bars mt-4" style="height: 190px">
  <div class="bar"><div class="v">1.63</div><div class="col" style="height: 48%"></div><div class="p">07-29 AN001</div></div>
  <div class="bar"><div class="v">2.3〜2.8</div><div class="col" style="height: 76%"></div><div class="p">10-15 AN017</div></div>
  <div class="bar top"><div class="v">2.95</div><div class="col" style="height: 87%"></div><div class="p">最終 public</div></div>
  <div class="bar top"><div class="v">3.23</div><div class="col" style="height: 95%"></div><div class="p">最終 private</div></div>
</div>

<div class="grid grid-cols-3 gap-4 mt-5">
  <div class="card"><div class="ttl">1 本対 1 本の線 8.3pt</div><div class="sub">≈ 10 タスク。狙った改善は 1〜3 タスクの桁</div></div>
  <div class="card"><div class="ttl">同じ物で 21.39 / 30.28</div><div class="sub">exp037 / exp046。差 8.89</div></div>
  <div class="card"><div class="ttl">上位も同じ</div><div class="sub">3 位: 同じ notebook 4 本で private 83.89〜88.06</div></div>
</div>

---

# 同じ系統の中では public が private を写さない

<div class="grid grid-cols-5 gap-6 mt-4 items-center">
<div class="text-center col-span-2">
  <div class="mute text-sm">同じ系統の中の public × private（Pearson）</div>
  <div class="flex justify-center gap-6 mt-3">
    <div><div class="big" style="font-size: 2.4rem">−0.19</div><div class="mute text-sm mt-2">NVARC 系 fork 26 本</div></div>
    <div><div class="big" style="font-size: 2.4rem">−0.03</div><div class="mute text-sm mt-2">蒸留 adapter 8 本</div></div>
  </div>
  <div class="mute text-sm mt-4">全 65 本では 0.93。高い相関は系統の違いが作る</div>
</div>
<div class="compact col-span-3">

| 組 | public | private |
|---|---|---|
| exp157 v2 / exp161（見捨て +0.1h） | **50.56** / 40.28 | 40.83 / **46.25** |
| 本家系統 5 本 | 29.72 ×5 | 21.11〜27.08 |
| exp068 ×3（同じ版） | 38.61〜41.67 | 30.14〜32.22 |

</div>
</div>

<div class="callout">Gemma 4 は同じ zip 8 本で 0.50（public の高い回が当たった）。今回は成り立たない</div>

---

# 手元の計器は LB で確かめないまま終わった

<div class="grid grid-cols-2 gap-8 mt-6 items-center">
<div class="text-center">
  <div class="mute text-sm">h1（33 タスク）× private（adapter 5 種）</div>
  <div class="big mt-2">0.00</div>
  <div class="mute mt-2">Spearman（public では 0.50）</div>
  <div class="mute text-sm mt-4">h1 で最高の sft128 が private で最低（29.31）</div>
</div>
<div class="flex flex-col gap-3">
  <div class="card c-bad"><div class="ttl">層化 32 タスク: LB と対にした提出が 0</div><div class="sub">「LB との対応は未較正」のまま</div></div>
  <div class="card c-bad"><div class="ttl">見込みの LB: 4 本中 3 本で LB より高い</div><div class="sub">平均 +3.05・exp024 は −8.2 外れた</div></div>
  <div class="card c-mid"><div class="ttl">上位: 12h を時間ごと模擬して差分だけ使う</div><div class="sub">それでも手元は LB より楽観的（×0.86・+6〜9）</div></div>
</div>
</div>

<div class="callout">CLAUDE.md に「序盤に CV が LB を予測するか確かめる」と書いてあったのに、実行しなかった</div>

---

# 最終選択：public 最高 ≠ private 最高

<div class="grid grid-cols-5 gap-6 mt-4">
<div class="col-span-3 compact">

| 選び方 | private | 順位 | メダル |
|---|---|---|---|
| **実際**（exp157 v2 ＋ exp127） | 40.83 | 93 | 銀 |
| exp157 v2 ＋ exp161 | 46.25 | 80 | 銀 |
| 参考: fork の時期の最高 | 27.08 | 184〜193 | 銅 |
| 参考: late の exp162 | 89.17 | 3 | 金 |

</div>
<div class="col-span-2 flex flex-col gap-3">
  <div class="card c-mid"><div class="ttl">「同じ経路は保険にならない」</div><div class="sub">だから 2 本目は exp127。実際は同じ経路の 2 本の private の差が 5.42（SD の 1.7 倍）</div></div>
  <div class="card c-good"><div class="ttl">どの 2 本でも銀のまま</div><div class="sub">締切内の private 最高 46.25 &lt; 金線 78.33。損は 13 位分</div></div>
</div>
</div>

<div class="callout">メダルの色を決めたのは選び方ではなく土台</div>

---

# private での位置

<div class="chart mt-6"><svg viewBox="0 0 900 300" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:inherit"><text x="318" y="24.8" fill="#e2e8f0" style="font-size:14px" text-anchor="end">private 1 位（Chen）</text><rect x="330" y="6.0" width="456.2" height="23.5" rx="6" fill="#94a3b8" opacity="0.55"/><text x="794.2" y="24.8" fill="#94a3b8" style="font-size:14px;font-weight:800">91.25</text><text x="318" y="62.2" fill="#e2e8f0" style="font-size:14px" text-anchor="end">exp162（late・10 位の notebook）</text><rect x="330" y="43.5" width="445.9" height="23.5" rx="6" fill="#fbbf24" opacity="0.95"/><text x="783.9" y="62.2" fill="#fbbf24" style="font-size:14px;font-weight:800">89.17</text><text x="318" y="99.8" fill="#e2e8f0" style="font-size:14px" text-anchor="end">金線（17 位）</text><rect x="330" y="81.0" width="391.6" height="23.5" rx="6" fill="#fde68a" opacity="0.55"/><text x="729.6" y="99.8" fill="#fde68a" style="font-size:14px;font-weight:800">78.33</text><text x="318" y="137.2" fill="#e2e8f0" style="font-size:14px" text-anchor="end">exp161（選ばなかった）</text><rect x="330" y="118.5" width="231.2" height="23.5" rx="6" fill="#5eead4" opacity="0.95"/><text x="569.2" y="137.2" fill="#5eead4" style="font-size:14px;font-weight:800">46.25</text><text x="318" y="174.8" fill="#e2e8f0" style="font-size:14px" text-anchor="end">exp157 v2（採用・93 位）</text><rect x="330" y="156.0" width="204.2" height="23.5" rx="6" fill="#5eead4" opacity="0.95"/><text x="542.1" y="174.8" fill="#5eead4" style="font-size:14px;font-weight:800">40.83</text><text x="318" y="212.2" fill="#e2e8f0" style="font-size:14px" text-anchor="end">exp127（final の 2 本目）</text><rect x="330" y="193.5" width="189.6" height="23.5" rx="6" fill="#5eead4" opacity="0.95"/><text x="527.6" y="212.2" fill="#5eead4" style="font-size:14px;font-weight:800">37.92</text><text x="318" y="249.8" fill="#e2e8f0" style="font-size:14px" text-anchor="end">銀線（177 位）</text><rect x="330" y="231.0" width="137.5" height="23.5" rx="6" fill="#cbd5e1" opacity="0.55"/><text x="475.5" y="249.8" fill="#cbd5e1" style="font-size:14px;font-weight:800">27.50</text><text x="318" y="287.2" fill="#e2e8f0" style="font-size:14px" text-anchor="end">銅線（354 位）</text><rect x="330" y="268.5" width="127.1" height="23.5" rx="6" fill="#d6a46a" opacity="0.55"/><text x="465.1" y="287.2" fill="#d6a46a" style="font-size:14px;font-weight:800">25.42</text></svg></div>

<div class="mute text-sm mt-2">exp162 は締切後の提出で順位は付かない。点だけなら 3 位相当で、同じ notebook の作者の 4 本（83.89〜88.06）の帯の上端</div>

---

# 上位との差：土台のモデルと使い方

private 上位 20 で writeup のある 16 チーム中 12 が Flash-Next の REPL agent

<div class="grid grid-cols-3 gap-6 mt-4">
<div class="col-span-2 compact">

| | 上位の多く | 私たち |
|---|---|---|
| モデル | **Flash-Next**（MoE を剪定・2〜4 bit） | 27B（dense・FP8） |
| 解き方 | **多ターン REPL agent**・train で検算 | 直答 |
| KV | 4.4M〜10.3M（28〜128 本 × 100k〜260k） | 1.11M |
| 学習 | ほぼなし（量子化の回復だけ） | LoRA 蒸留 |

</div>
<div class="flex flex-col gap-3">
  <div class="card"><div class="ttl">資源は律速ではない</div><div class="sub">3 位は $450・11 位は ~$350・14 位は 4 日</div></div>
  <div class="card"><div class="ttl">差に入らないもの（SOFT）</div><div class="sub">TTT（上位で 1 チーム）・大規模な学習。「27B の思考を短くする蒸留」は上位の勝ち筋に出てこない</div></div>
</div>
</div>

---

# Flash-Next を直答だけで測って閉じた

<div class="matrix mt-6">
  <div></div>
  <div class="hd">直答 / 1 回書き</div>
  <div class="hd">多ターン REPL agent</div>
  <div class="hd">27B</div>
  <div class="card cell c-mid"><div class="sub">私たちの本線</div><div class="num" style="color: var(--c-accent-2)">40.83</div><div class="sub">exp157 v2（private）</div></div>
  <div class="card cell"><div class="sub">ゲームハーネス（exp012）</div><div class="num mute">16.11</div><div class="sub">public。他チームの 27B agent も 16〜34</div></div>
  <div class="hd">Flash-Next</div>
  <div class="card cell c-bad"><div class="sub">exp118（10-23）h1 で直答 19.5 対 27B 18.25</div><div class="num bad">区別できない</div><div class="sub">→ 軸を閉じた（SOFT）</div></div>
  <div class="card cell c-good"><div class="sub"><b>測らなかった</b>。締切後に 10 位の notebook（exp162）</div><div class="num good">89.17</div><div class="sub">private・3 位相当</div></div>
</div>

<div class="callout">上位の申告: 同じモデルで REPL agent 70.9 対 直答 45.9。上位の構成は締切後まで分からなかったが、当時公開されていた一番強い使い方（10-01 の ARC3 の agent）も測らなかった</div>

---

# 次にやること（判断の規則）

<div class="grid grid-cols-2 gap-3 mt-3 lessons">
  <div class="card"><div class="ttl"><span class="text-teal-300">1</span>閉じる前に、その時点で公開されている一番強い使い方で 1 回は測る</div><div class="sub">見出しに測ったセルと再開条件を書く。留保: 10 月の Flash-Next は L4 で重かった。27B でも後学習で金（12 位）</div></div>
  <div class="card"><div class="ttl"><span class="text-teal-300">2</span>金線が公開情報で説明できないほど跳ねたら、土台を探す</div><div class="sub">10-16 に「差は公開情報の外」と書いたのに蒸留へ進んだ。強い公開解は差分なしで再現</div></div>
  <div class="card"><div class="ttl"><span class="text-teal-300">3</span>揺れは序盤に同じ構成 3 本以上で測る</div><div class="sub">線より小さい改善は LB では読まない前提で。留保: 3 本でも SD を小さく見積もりうる</div></div>
  <div class="card"><div class="ttl"><span class="text-teal-300">4</span>final の規則は連動を測ってから決める</div><div class="sub">Gemma 4 は 0.50、今回は −0.03。留保: 今回はどの 2 本でも銀</div></div>
  <div class="card"><div class="ttl"><span class="text-teal-300">5</span>計器は LB と対で確かめてから採否に使う</div><div class="sub">差分の向きだけ使う。留保: 照らす側の LB も 1 本では足りない</div></div>
  <div class="card"><div class="ttl"><span class="text-teal-300">6</span>時間は先に土台の決定へ。蒸留と速さは後</div><div class="sub">留保: 蒸留は群で private +6.45。4 日で金のチームもいる</div></div>
</div>

---

# 総括

<div class="grid grid-cols-3 gap-3 mt-4 lessons">
  <div class="card c-bad"><div class="ttl">もう 1 つのミス: 時間とチーム</div><div class="sub">約 7 か月あったのに、公開の系列では難しいと諦めて、本腰は残り 1 か月（10-02〜）。チームも組まず、merger の期限（10-26）も越えた</div></div>
  <div class="card c-mid"><div class="ttl">到達点</div><div class="sub">Flash-Next を見落としたうえで、ソロ・1 か月で届く範囲としてはそこそこ。LoRA の蒸留・FP8 への焼き込み・serving の最適化を本番まで通した経験になった</div></div>
  <div class="card"><div class="ttl">去年との比較</div><div class="sub">2025 年は private 13 位タイ（public 7.08 → 5.28）、今年は 93 位。できることは増えたのに順位は下がった。ただし去年は、最後に公開された notebook の派生がたまたま伸びた運の成分が大きい</div></div>
</div>

<div class="callout">7. ソロで通すなら期間をフルに使う。時間も資源も限られるならチームを組む（ARC3 の「チームか時間で補う」に続く 2 例目）</div>

---
layout: end
---

# ありがとうございました

<div class="mute mt-4">ARC Prize Foundation・Kaggle・公開 notebook と writeup を共有してくださった皆さんに感謝します</div>
