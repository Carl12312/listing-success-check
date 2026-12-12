"""Visual layer for the seller interface."""

from __future__ import annotations

from html import escape
from math import cos, pi, sin

INDIGO, VIOLET = "#6366F1", "#8B5CF6"
CHART = {"raises": "#10B981", "lowers": "#F43F5E", "assumed": "#CBD5E1"}
BAND_STYLE = {
    "higher than typical": ("#10B981", "#34D399", "good"),
    "lower than typical": ("#F43F5E", "#FB923C", "bad"),
    "about typical": (INDIGO, VIOLET, "mid"),
}

_ICON_PATHS = {
    "edit": '<path d="M4 20h4L19 9l-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/>',
    "gauge": '<path d="M4 15a8 8 0 1 1 16 0"/><path d="M12 15l4-5"/><circle cx="12" cy="15" r="1.4"/>',
    "bars": '<path d="M5 20V11"/><path d="M12 20V5"/><path d="M19 20v-6"/>',
    "wrench": '<path d="M14.5 5.5a4 4 0 0 0 4.9 4.9L13 17l-3 3-3-3 3-3 6.4-6.4z"/>',
    "thumb": '<path d="M7 11v9H4v-9h3z"/><path d="M7 11l4-7c1.5 0 2.5 1 2 3l-1 3h6a2 2 0 0 1 2 2.3l-1.2 6A2 2 0 0 1 16.8 20H7"/>',
    "dot": '<circle cx="12" cy="12" r="3"/><circle cx="12" cy="12" r="8"/>',
    "history": '<path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4v4h4"/><path d="M12 8v4l3 2"/>',
    "shield": '<path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6l7-3z"/><path d="M9 12l2 2 4-4"/>',
    "layers": '<path d="M12 4l8 4-8 4-8-4 8-4z"/><path d="M4 12l8 4 8-4"/><path d="M4 16l8 4 8-4"/>',
    "spark": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6"/>',
}


def icon(name: str, size: int = 20) -> str:
    return (f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{_ICON_PATHS[name]}</svg>')


HERO_ART = """
<svg class="hero-art" viewBox="0 0 360 260" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="hg1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#ffffff" stop-opacity=".95"/>
      <stop offset="1" stop-color="#ffffff" stop-opacity=".75"/>
    </linearGradient>
    <linearGradient id="hg2" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#6366F1"/><stop offset="1" stop-color="#A855F7"/>
    </linearGradient>
    <linearGradient id="hg3" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0" stop-color="#A5B4FC"/><stop offset="1" stop-color="#6366F1"/>
    </linearGradient>
  </defs>
  <circle cx="290" cy="60" r="56" fill="#ffffff" opacity=".12"/>
  <circle cx="70" cy="215" r="40" fill="#ffffff" opacity=".10"/>
  <g class="float-a">
    <rect x="28" y="40" width="150" height="178" rx="18" fill="url(#hg1)"/>
    <rect x="44" y="56" width="118" height="78" rx="12" fill="#EEF2FF"/>
    <path d="M70 116l20-24 16 18 10-10 22 16z" fill="#C7D2FE"/>
    <circle cx="134" cy="76" r="9" fill="#E0E7FF"/>
    <rect x="44" y="146" width="96" height="9" rx="4.5" fill="#CBD5E1"/>
    <rect x="44" y="162" width="70" height="7" rx="3.5" fill="#E2E8F0"/>
    <rect x="44" y="186" width="54" height="18" rx="9" fill="url(#hg2)"/>
    <rect x="128" y="188" width="34" height="14" rx="7" fill="#E2E8F0"/>
  </g>
  <g class="float-b">
    <rect x="196" y="22" width="138" height="104" rx="18" fill="url(#hg1)"/>
    <circle cx="236" cy="74" r="24" fill="none" stroke="#E0E7FF" stroke-width="8"/>
    <circle cx="236" cy="74" r="24" fill="none" stroke="url(#hg2)" stroke-width="8"
            stroke-linecap="round" stroke-dasharray="105 151" transform="rotate(-90 236 74)"/>
    <rect x="272" y="56" width="46" height="8" rx="4" fill="#CBD5E1"/>
    <rect x="272" y="72" width="34" height="7" rx="3.5" fill="#E2E8F0"/>
    <rect x="272" y="86" width="40" height="7" rx="3.5" fill="#E2E8F0"/>
  </g>
  <g class="float-c">
    <rect x="196" y="140" width="138" height="96" rx="18" fill="url(#hg1)"/>
    <line x1="265" y1="152" x2="265" y2="224" stroke="#E2E8F0" stroke-width="2"/>
    <rect x="265" y="158" width="52" height="11" rx="5.5" fill="#34D399"/>
    <rect x="265" y="176" width="30" height="11" rx="5.5" fill="#6EE7B7"/>
    <rect x="231" y="194" width="34" height="11" rx="5.5" fill="#FB7185"/>
    <rect x="249" y="212" width="16" height="11" rx="5.5" fill="#CBD5E1"/>
  </g>
  <path class="twinkle" d="M186 20l3 8 8 3-8 3-3 8-3-8-8-3 8-3z" fill="#ffffff"/>
  <path class="twinkle t2" d="M20 120l2 5 5 2-5 2-2 5-2-5-5-2 5-2z" fill="#ffffff"/>
</svg>
"""

EMPTY_ART = """
<svg viewBox="0 0 200 150" width="190" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs><linearGradient id="eg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#6366F1"/><stop offset="1" stop-color="#A855F7"/></linearGradient></defs>
  <ellipse cx="100" cy="138" rx="62" ry="7" fill="#E2E8F0"/>
  <g class="float-a">
    <rect x="58" y="18" width="84" height="110" rx="14" fill="#ffffff" stroke="#E2E8F0" stroke-width="2"/>
    <rect x="82" y="10" width="36" height="16" rx="8" fill="url(#eg)"/>
    <circle cx="76" cy="50" r="6" fill="#EEF2FF"/><path d="M73 50l2.2 2.2 4-4.4" stroke="#6366F1" stroke-width="2" fill="none" stroke-linecap="round"/>
    <rect x="88" y="46" width="40" height="8" rx="4" fill="#E2E8F0"/>
    <circle cx="76" cy="74" r="6" fill="#EEF2FF"/><path d="M73 74l2.2 2.2 4-4.4" stroke="#6366F1" stroke-width="2" fill="none" stroke-linecap="round"/>
    <rect x="88" y="70" width="32" height="8" rx="4" fill="#E2E8F0"/>
    <circle cx="76" cy="98" r="6" fill="#F1F5F9"/>
    <rect x="88" y="94" width="36" height="8" rx="4" fill="#F1F5F9"/>
  </g>
  <path class="twinkle" d="M160 34l2.5 6 6 2.5-6 2.5-2.5 6-2.5-6-6-2.5 6-2.5z" fill="#A855F7"/>
  <path class="twinkle t2" d="M38 86l2 4.5 4.5 2-4.5 2-2 4.5-2-4.5-4.5-2 4.5-2z" fill="#6366F1"/>
</svg>
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root{
  --ink:#0F172A; --muted:#64748B; --line:#E7EAF3; --card:#FFFFFF;
  --indigo:#6366F1; --violet:#8B5CF6; --good:#10B981; --bad:#F43F5E;
  --shadow:0 1px 2px rgba(15,23,42,.04), 0 8px 24px -8px rgba(15,23,42,.10);
  --shadow-lg:0 2px 4px rgba(15,23,42,.04), 0 18px 40px -12px rgba(79,70,229,.25);
}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select{
  font-family:'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}
.stApp{
  background:
    radial-gradient(1200px 500px at 85% -10%, rgba(139,92,246,.10), transparent 60%),
    radial-gradient(900px 400px at -10% 10%, rgba(99,102,241,.08), transparent 60%),
    #F6F7FB;
}
[data-testid="stHeader"]{ background:transparent; }
[data-testid="stDecoration"]{ display:none; }
.block-container{ max-width:1120px; padding-top:2.2rem; padding-bottom:4rem; }
h1,h2,h3,h4{ letter-spacing:-.02em; color:var(--ink); }

@keyframes fadeUp{ from{opacity:0; transform:translateY(14px);} to{opacity:1; transform:none;} }
@keyframes fadeIn{ from{opacity:0;} to{opacity:1;} }
@keyframes float{ 0%,100%{transform:translateY(0);} 50%{transform:translateY(-7px);} }
@keyframes twinkle{ 0%,100%{opacity:.25; transform:scale(.8);} 50%{opacity:1; transform:scale(1.1);} }
@keyframes pop{ 0%{opacity:0; transform:scale(.92);} 100%{opacity:1; transform:scale(1);} }
@keyframes shimmer{ from{background-position:200% 0;} to{background-position:-200% 0;} }
.float-a{ animation:float 6s ease-in-out infinite; }
.float-b{ animation:float 7s ease-in-out .6s infinite; }
.float-c{ animation:float 6.5s ease-in-out 1.2s infinite; }
.twinkle{ transform-box:fill-box; transform-origin:center; animation:twinkle 2.8s ease-in-out infinite; }
.twinkle.t2{ animation-delay:1.3s; }
.reveal{ animation:fadeUp .6s cubic-bezier(.2,.7,.2,1) both; }
.d1{ animation-delay:.08s; } .d2{ animation-delay:.16s; } .d3{ animation-delay:.24s; } .d4{ animation-delay:.32s; }

.hero{
  position:relative; overflow:hidden; border-radius:28px; padding:38px 40px;
  background:linear-gradient(120deg,#4F46E5 0%,#6366F1 40%,#8B5CF6 75%,#A855F7 100%);
  color:#fff; box-shadow:var(--shadow-lg); display:grid; grid-template-columns:1.25fr 1fr;
  gap:12px; align-items:center; animation:fadeUp .7s cubic-bezier(.2,.7,.2,1) both;
}
.hero::after{
  content:""; position:absolute; inset:0; pointer-events:none;
  background:radial-gradient(500px 200px at 20% 0%, rgba(255,255,255,.18), transparent 70%);
}
.hero .eyebrow{
  display:inline-flex; gap:8px; align-items:center; font-size:.78rem; font-weight:600;
  letter-spacing:.04em; text-transform:uppercase; background:rgba(255,255,255,.16);
  border:1px solid rgba(255,255,255,.28); padding:6px 12px; border-radius:999px;
  backdrop-filter:blur(6px);
}
.hero h1{ color:#fff !important; font-size:2.6rem; line-height:1.08; font-weight:800;
  margin:16px 0 10px; padding:0; }
.hero p{ color:rgba(255,255,255,.88); font-size:1.05rem; line-height:1.55; margin:0 0 18px; max-width:30rem; }
.hero .chips{ display:flex; flex-wrap:wrap; gap:8px; }
.hero .chip{ font-size:.82rem; font-weight:500; padding:6px 12px; border-radius:999px;
  background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); }
.hero .chip b{ font-weight:700; }
.hero-art{ width:100%; height:auto; filter:drop-shadow(0 18px 30px rgba(30,27,75,.25)); }
@media (max-width: 760px){
  .hero{ grid-template-columns:1fr; padding:28px 24px; }
  .hero h1{ font-size:2rem; }
  .hero-art{ max-width:320px; margin:0 auto; }
}

.steps{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:22px 0 8px; }
.step{ background:var(--card); border:1px solid var(--line); border-radius:18px; padding:16px 18px;
  display:flex; gap:14px; align-items:center; box-shadow:var(--shadow);
  transition:transform .2s ease, box-shadow .2s ease; }
.step:hover{ transform:translateY(-2px); box-shadow:var(--shadow-lg); }
.step .num{ flex:none; width:40px; height:40px; border-radius:12px; display:grid; place-items:center;
  color:var(--indigo); background:linear-gradient(135deg,#EEF2FF,#F5F3FF); }
.step b{ display:block; color:var(--ink); font-size:.95rem; }
.step span{ color:var(--muted); font-size:.83rem; }
@media (max-width: 760px){ .steps{ grid-template-columns:1fr; } }

.sec{ display:flex; align-items:center; gap:10px; margin:6px 0 4px; }
.sec .ic-wrap{ width:34px; height:34px; border-radius:10px; display:grid; place-items:center;
  background:linear-gradient(135deg,#EEF2FF,#F5F3FF); color:var(--indigo); }
.sec h3{ margin:0 !important; padding:0 !important; font-size:1.15rem !important; font-weight:700; }
.sec-sub{ color:var(--muted); font-size:.88rem; margin:2px 0 10px 44px; }

[data-testid="stForm"], [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"]{
  background:var(--card); border:1px solid var(--line) !important; border-radius:22px !important;
  box-shadow:var(--shadow); animation:fadeUp .6s cubic-bezier(.2,.7,.2,1) both;
}
[data-testid="stForm"]{ padding:22px 22px 18px; }
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"]{ padding:18px 14px 8px; overflow:hidden; }
.hero [data-testid="stHeaderActionElements"], .sec [data-testid="stHeaderActionElements"],
.result [data-testid="stHeaderActionElements"], .empty [data-testid="stHeaderActionElements"]{ display:none; }

[data-baseweb="select"] > div, [data-baseweb="textarea"],
[data-testid="stTextInput"] [data-baseweb="input"], [data-testid="stNumberInputContainer"]{
  border:1px solid #E2E8F0 !important; border-radius:12px !important; background:#FBFCFE !important;
  transition:border-color .15s ease, box-shadow .15s ease; overflow:hidden;
}
[data-testid="stNumberInputContainer"] [data-baseweb="input"]{ border:0 !important; background:transparent !important; }
[data-baseweb="input"] input, [data-baseweb="base-input"], [data-baseweb="textarea"] textarea,
[data-testid="stNumberInputContainer"] button{ background:transparent !important; }
[data-testid="stNumberInputContainer"] button:hover{ background:#EEF2FF !important; color:var(--indigo) !important; }
[data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within,
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within, [data-testid="stNumberInputContainer"]:focus-within{
  border-color:var(--indigo) !important; box-shadow:0 0 0 4px rgba(99,102,241,.12) !important;
}
[data-testid="stWidgetLabel"] p{ font-weight:600 !important; color:#334155 !important; font-size:.9rem !important; }
[data-testid="stExpander"] details{ border-radius:14px !important; border-color:var(--line) !important; background:#FBFCFE; }

[data-testid="stFormSubmitButton"] button, .stButton button[kind="primary"]{
  width:100%; border:0 !important; border-radius:14px !important; padding:.75rem 1rem !important;
  font-weight:700 !important; font-size:1rem !important; color:#fff !important;
  background:linear-gradient(90deg,#6366F1,#8B5CF6,#6366F1) !important; background-size:200% 100% !important;
  box-shadow:0 10px 24px -10px rgba(99,102,241,.7) !important;
  transition:transform .15s ease, box-shadow .15s ease !important;
}
[data-testid="stFormSubmitButton"] button:hover{
  transform:translateY(-1px); animation:shimmer 2.2s linear infinite;
  box-shadow:0 14px 30px -10px rgba(99,102,241,.85) !important;
}
[data-testid="stFormSubmitButton"] button p{ color:#fff !important; font-weight:700 !important; }

[data-testid="stRadio"] [role="radiogroup"]{ gap:8px; flex-wrap:wrap; }
[data-testid="stRadio"] [role="radiogroup"] > label{
  background:#fff; border:1px solid var(--line); border-radius:999px; padding:6px 14px 6px 10px;
  margin:0 !important; box-shadow:var(--shadow); transition:all .15s ease;
}
[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked){
  border-color:var(--indigo); background:#EEF2FF; box-shadow:0 0 0 3px rgba(99,102,241,.12);
}

[data-testid="stCaptionContainer"]{ color:var(--muted) !important; }

.result{ background:var(--card); border:1px solid var(--line); border-radius:22px; padding:22px;
  box-shadow:var(--shadow-lg); animation:pop .5s cubic-bezier(.2,.7,.2,1) both; }
.result .top{ display:flex; gap:20px; align-items:center; }
.ring{ position:relative; width:150px; height:150px; flex:none; }
.ring svg{ width:150px; height:150px; }
.ring .mid{ position:absolute; inset:0; display:grid; place-content:center; text-align:center; }
.ring .pct{ font-size:2.3rem; font-weight:800; color:var(--ink); letter-spacing:-.03em; line-height:1; }
.ring .lab{ font-size:.72rem; color:var(--muted); margin-top:4px; }
.result h4{ margin:0 0 6px !important; padding:0 !important; font-size:1rem !important; color:var(--muted) !important; font-weight:600 !important; }
.pill{ display:inline-flex; align-items:center; gap:6px; padding:6px 12px; border-radius:999px;
  font-weight:700; font-size:.88rem; }
.pill.good{ background:#ECFDF5; color:#047857; }
.pill.bad{ background:#FFF1F2; color:#BE123C; }
.pill.mid{ background:#EEF2FF; color:#4338CA; }
.kv{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:16px; }
.kv div{ background:#F8FAFC; border:1px solid var(--line); border-radius:14px; padding:10px 12px; }
.kv small{ display:block; color:var(--muted); font-size:.75rem; }
.kv b{ font-size:1.15rem; color:var(--ink); }
.kv .up{ color:#047857; } .kv .down{ color:#BE123C; }
.legend-dot{ display:inline-block; width:10px; height:10px; border-radius:50%; margin:0 4px 0 0; vertical-align:middle; }

.empty{ background:var(--card); border:1px dashed #C7D2FE; border-radius:22px; padding:26px 22px;
  text-align:center; box-shadow:var(--shadow); animation:fadeUp .6s cubic-bezier(.2,.7,.2,1) both .1s; }
.empty h4{ margin:8px 0 6px !important; padding:0 !important; font-size:1.1rem !important; }
.empty p{ color:var(--muted); font-size:.92rem; margin:0 0 14px; }
.empty ul{ list-style:none; padding:0; margin:0; text-align:left; display:grid; gap:8px; }
.empty li{ display:flex; gap:10px; align-items:flex-start; font-size:.88rem; color:#334155;
  background:#F8FAFC; border-radius:12px; padding:10px 12px; margin:0; }
.empty li .ic{ color:var(--indigo); flex:none; margin-top:1px; }

.advice{ background:var(--card); border:1px solid var(--line); border-radius:20px; padding:18px 18px 14px;
  box-shadow:var(--shadow); height:100%; }
.advice .hd{ display:flex; align-items:center; gap:10px; margin-bottom:10px; }
.advice .hd .ic-wrap{ width:32px; height:32px; border-radius:10px; display:grid; place-items:center; }
.advice.change .ic-wrap{ background:#FFF1F2; color:#E11D48; }
.advice.favour .ic-wrap{ background:#ECFDF5; color:#059669; }
.advice.neutral .ic-wrap{ background:#F1F5F9; color:#475569; }
.advice .hd strong{ font-size:1rem; color:var(--ink); }
.advice ul{ margin:0; padding:0; list-style:none; display:grid; gap:8px; }
.advice li{ margin:0; padding:10px 12px; border-radius:12px; background:#F8FAFC; font-size:.9rem;
  line-height:1.45; color:#334155; border-left:3px solid transparent; }
.advice.change li{ border-left-color:#FB7185; }
.advice.favour li{ border-left-color:#34D399; }
.advice.neutral li{ border-left-color:#CBD5E1; }
.advice li b{ color:var(--ink); }
.advice .none{ color:var(--muted); font-size:.9rem; }

.note{ display:flex; gap:12px; align-items:flex-start; background:#F8FAFC; border:1px solid var(--line);
  border-radius:16px; padding:14px 16px; color:#475569; font-size:.88rem; line-height:1.5; }
.note .ic{ color:var(--indigo); flex:none; margin-top:2px; }

[data-baseweb="tab-list"]{ gap:8px; background:#fff; border:1px solid var(--line); border-radius:999px;
  padding:6px; width:fit-content; margin:22px 0 4px; box-shadow:var(--shadow); }
[data-baseweb="tab-list"] button[role="tab"]{ border-radius:999px; padding:8px 20px; height:auto; }
[data-baseweb="tab-list"] button[role="tab"] p{ font-weight:600; font-size:.95rem; }
[data-baseweb="tab-list"] button[aria-selected="true"]{ background:linear-gradient(90deg,#6366F1,#8B5CF6); }
[data-baseweb="tab-list"] button[aria-selected="true"] p{ color:#fff !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"]{ display:none; }
.footer{ text-align:center; color:#94A3B8; font-size:.8rem; margin-top:36px; }

@media (prefers-reduced-motion: reduce){
  *, *::before, *::after{ animation:none !important; transition:none !important; }
}
</style>
"""


def hero(n_train: int, n_factors: int) -> str:
    return f"""
<div class="hero">
  <div>
    <span class="eyebrow">{icon('spark', 15)} Explainable AI for small sellers</span>
    <h1>Will this listing sell well?</h1>
    <p>Describe your product <b>before</b> you list it. You get an estimated chance of
       success and a clear breakdown of what is pushing it up or down.</p>
    <div class="chips">
      <span class="chip">Learned from <b>{n_train:,}</b> real products</span>
      <span class="chip"><b>{n_factors}</b> listing factors</span>
      <span class="chip">Every estimate explained</span>
    </div>
  </div>
  <div>{HERO_ART}</div>
</div>
"""


def steps() -> str:
    items = [("edit", "Describe your listing", "Price, photos, text, size"),
             ("gauge", "Get your estimate", "Compared with a typical listing"),
             ("bars", "See what drives it", "And what you could change")]
    cells = "".join(
        f'<div class="step reveal d{i + 1}"><div class="num">{icon(ic, 20)}</div>'
        f'<div><b>{i + 1}. {t}</b><span>{s}</span></div></div>'
        for i, (ic, t, s) in enumerate(items))
    return f'<div class="steps">{cells}</div>'


def section(ic: str, title: str, sub: str = "") -> str:
    out = (f'<div class="sec reveal"><div class="ic-wrap">{icon(ic, 18)}</div>'
           f'<h3>{escape(title)}</h3></div>')
    if sub:
        out += f'<div class="sec-sub">{escape(sub)}</div>'
    return out


def empty_state() -> str:
    tips = [("edit", "Fill in what you know now. Anything left empty is assumed typical."),
            ("gauge", "Press <b>Check my listing</b> to get your estimate."),
            ("history", "Change something and check again to compare the two versions.")]
    lis = "".join(f"<li>{icon(i, 18)}<span>{t}</span></li>" for i, t in tips)
    return (f'<div class="empty">{EMPTY_ART}<h4>Your result will appear here</h4>'
            f'<p>Fill in the form and press <b>Check my listing</b>.</p><ul>{lis}</ul></div>')


def result_card(p: float, base: float, band: str) -> str:
    """Animated gauge with the estimate; a tick on the ring marks the typical listing."""
    c1, c2, tone = BAND_STYLE.get(band, BAND_STYLE["about typical"])
    r, cx = 60, 75
    full = 2 * pi * r
    off = full * (1 - max(0.0, min(1.0, p)))
    a = 2 * pi * base - pi / 2
    mx, my = cx + r * cos(a), cx + r * sin(a)
    pct, bpct = round(100 * p), round(100 * base)
    diff = round(100 * (p - base))
    arrow = "up" if diff > 0 else "down" if diff < 0 else ""
    return f"""
<style>
@keyframes fill-{pct}{{ from{{stroke-dashoffset:{full:.1f};}} to{{stroke-dashoffset:{off:.1f};}} }}
.ring .arc-{pct}{{ stroke-dasharray:{full:.1f}; stroke-dashoffset:{off:.1f};
  animation:fill-{pct} 1.3s cubic-bezier(.2,.7,.2,1) both .15s; }}
</style>
<div class="result" role="group" aria-label="Estimated chance of success" data-pct="{pct}">
  <div class="top">
    <div class="ring">
      <svg viewBox="0 0 150 150">
        <defs><linearGradient id="rg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient></defs>
        <circle cx="{cx}" cy="{cx}" r="{r}" fill="none" stroke="#EEF2F7" stroke-width="13"/>
        <circle class="arc arc-{pct}" cx="{cx}" cy="{cx}" r="{r}" fill="none" stroke="url(#rg)"
          stroke-width="13" stroke-linecap="round" transform="rotate(-90 {cx} {cx})"
          stroke-dasharray="{full:.1f}" stroke-dashoffset="{off:.1f}"/>
        <circle cx="{mx:.1f}" cy="{my:.1f}" r="5.5" fill="#fff" stroke="#0F172A" stroke-width="2.2"/>
      </svg>
      <div class="mid"><div class="pct">{pct}%</div><div class="lab">chance of success</div></div>
    </div>
    <div>
      <h4>Estimated chance of success</h4>
      <span class="pill {tone}">This listing is {escape(band)}</span>
      <div style="color:#64748B;font-size:.82rem;margin-top:10px;">
        <span class="legend-dot" style="background:#fff;border:2px solid #0F172A;"></span>
        marks a typical listing on the ring</div>
    </div>
  </div>
  <div class="kv">
    <div><small>A typical listing</small><b>{bpct}%</b></div>
    <div><small>vs a typical listing</small><b class="{arrow}">{diff:+d} points</b></div>
  </div>
</div>
"""


def _line(text: str) -> str:
    head, sep, tail = text.partition(" (")
    return f"<b>{escape(head)}</b>{escape(sep + tail)}" if sep else escape(text)


def advice(kind: str, ic: str, title: str, lines: list[str], none: str = "") -> str:
    body = ("<ul>" + "".join(f"<li>{_line(t)}</li>" for t in lines) + "</ul>") if lines \
        else f'<div class="none">{escape(none)}</div>'
    return (f'<div class="advice {kind} reveal"><div class="hd"><div class="ic-wrap">'
            f'{icon(ic, 18)}</div><strong>{escape(title)}</strong></div>{body}</div>')


def note(text: str, ic: str = "shield") -> str:
    return f'<div class="note reveal">{icon(ic, 20)}<div>{escape(text)}</div></div>'


FOOTER = ('<div class="footer">Final Year Project · Asia Pacific University · '
          'Explainable AI product success prediction</div>')
