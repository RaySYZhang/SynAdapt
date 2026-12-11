"""Generate publication-grade top-conference vector schematics (SVG) for SynAdapt Fig 1 and Fig 2.

Follows nature-figure vector-schematic-style-rules.md:
- Pure white canvas (#FFFFFF), no outer top banner title
- Harmonious muted-jewel academic palette (Steel Blue, Teal, Indigo accent, Rose, Amber)
- Crisp orthogonal routing with zero text/box crossings
- Live editable SVG text (Arial/Helvetica sans-serif + Times New Roman italic math)
"""

from pathlib import Path
import os

OUT_DIR = Path(r"E:\Antigravity_Projs\SynAdapt\SynAdapt_Antigravity_Handoff\figures_optimized")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMMON_DEFS = """
  <defs>
    <style>
      .sans { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; }
      .math { font-family: 'Times New Roman', Georgia, serif; font-style: italic; }
      .math-up { font-family: 'Times New Roman', Georgia, serif; font-style: normal; }
      .h1 { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-weight: 700; font-size: 15px; fill: #0F172A; }
      .h2 { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-weight: 600; font-size: 12px; fill: #0F172A; }
      .body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-weight: 400; font-size: 10.5px; fill: #334155; }
      .small { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-weight: 400; font-size: 9.5px; fill: #475569; }
      .badge-txt { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-weight: 700; font-size: 12px; fill: #FFFFFF; }
      .eq { font-family: 'Times New Roman', Georgia, serif; font-size: 11.5px; fill: #0F172A; }
      .eq-sm { font-family: 'Times New Roman', Georgia, serif; font-size: 10px; fill: #1E293B; }
    </style>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#334155"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#2563EB"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#0D9488"/>
    </marker>
    <marker id="arr-indigo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#4F46E5"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arr-rose" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#E11D48"/>
    </marker>
  </defs>
"""


def build_fig1() -> str:
    # 16:9 widescreen double-column layout (1600 x 880)
    w, h = 1600, 880
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    svg.append(COMMON_DEFS)
    svg.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>')

    # =========================================================================
    # PANEL A: Multi-Cohort Benchmarks & Features (x=24..384, y=24..696)
    # =========================================================================
    svg.append("""
    <g id="panel-a">
      <rect x="24" y="24" width="360" height="672" rx="12" fill="#F8FAFF" stroke="#BFDBFE" stroke-width="1.5"/>
      <path d="M 24 36 Q 24 24 36 24 L 372 24 Q 384 24 384 36 L 384 64 L 24 64 Z" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.5"/>
      <rect x="38" y="33" width="22" height="22" rx="5" fill="#2563EB"/>
      <text x="49" y="48.5" text-anchor="middle" class="badge-txt">A</text>
      <text x="70" y="49" class="h1">Multi-Cohort Benchmarks &amp; Features</text>

      <!-- 3 Dataset Cards -->
      <rect x="38" y="80" width="106" height="142" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <!-- 96-well plate icon -->
      <rect x="59" y="94" width="64" height="44" rx="5" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.2"/>
      <g fill="#60A5FA">
        <circle cx="70" cy="105" r="3"/><circle cx="81" cy="105" r="3"/><circle cx="92" cy="105" r="3"/><circle cx="103" cy="105" r="3"/><circle cx="114" cy="105" r="3"/>
        <circle cx="70" cy="116" r="3"/><circle cx="81" cy="116" r="3" fill="#2563EB"/><circle cx="92" cy="116" r="3"/><circle cx="103" cy="116" r="3" fill="#2563EB"/><circle cx="114" cy="116" r="3"/>
        <circle cx="70" cy="127" r="3"/><circle cx="81" cy="127" r="3"/><circle cx="92" cy="127" r="3" fill="#2563EB"/><circle cx="103" cy="127" r="3"/><circle cx="114" cy="127" r="3"/>
      </g>
      <text x="91" y="158" text-anchor="middle" class="h2" style="font-size:10.5px">ALMANAC-COSMIC</text>
      <text x="91" y="176" text-anchor="middle" class="small">74,139 samples</text>
      <rect x="53" y="186" width="76" height="20" rx="10" fill="#DBEAFE"/>
      <text x="91" y="199.5" text-anchor="middle" class="small" style="fill:#1D4ED8;font-weight:600">0% masked</text>

      <rect x="151" y="80" width="106" height="142" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <!-- Petri dish icon -->
      <circle cx="204" cy="116" r="22" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.3"/>
      <circle cx="204" cy="116" r="16" fill="none" stroke="#5EEAD4" stroke-width="1" stroke-dasharray="3,2"/>
      <circle cx="198" cy="111" r="3" fill="#0D9488"/><circle cx="211" cy="115" r="2.5" fill="#14B8A6"/><circle cx="202" cy="123" r="2.8" fill="#0D9488"/>
      <text x="204" y="158" text-anchor="middle" class="h2" style="font-size:10.5px">ONEIL-COSMIC</text>
      <text x="204" y="176" text-anchor="middle" class="small">18,656 samples</text>
      <rect x="166" y="186" width="76" height="20" rx="10" fill="#CCFBF1"/>
      <text x="204" y="199.5" text-anchor="middle" class="small" style="fill:#0F766E;font-weight:600">0% masked</text>

      <rect x="264" y="80" width="106" height="142" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <!-- Masked matrix icon -->
      <g transform="translate(291,92)">
        <rect x="0" y="0" width="52" height="46" rx="4" fill="#F8FAFC" stroke="#64748B" stroke-width="1.1"/>
        <rect x="4" y="4" width="10" height="10" fill="#94A3B8"/><rect x="16" y="4" width="10" height="10" fill="#E2E8F0"/><rect x="28" y="4" width="10" height="10" fill="#CBD5E1"/><rect x="40" y="4" width="8" height="10" fill="#94A3B8"/>
        <rect x="4" y="18" width="10" height="10" fill="#E2E8F0"/><rect x="16" y="18" width="10" height="10" fill="#475569"/><rect x="28" y="18" width="10" height="10" fill="#E2E8F0"/><rect x="40" y="18" width="8" height="10" fill="#CBD5E1"/>
        <rect x="4" y="32" width="10" height="10" fill="#CBD5E1"/><rect x="16" y="32" width="10" height="10" fill="#E2E8F0"/><rect x="28" y="32" width="10" height="10" fill="#475569"/><rect x="40" y="32" width="8" height="10" fill="#E2E8F0"/>
      </g>
      <text x="317" y="158" text-anchor="middle" class="h2" style="font-size:10.5px">DrugComb</text>
      <text x="317" y="176" text-anchor="middle" class="small">81,928 samples</text>
      <rect x="276" y="186" width="82" height="20" rx="10" fill="#FEF3C7"/>
      <text x="317" y="199.5" text-anchor="middle" class="small" style="fill:#B45309;font-weight:600">67.4% masked</text>

      <!-- Section label -->
      <text x="204" y="246" text-anchor="middle" class="h2" style="fill:#1E40AF">Four Multimodal Inputs</text>

      <!-- 2x2 Modality Cards -->
      <!-- Card 1: Descriptors D -->
      <rect x="38" y="258" width="160" height="168" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <!-- Benzene ring icon -->
      <g transform="translate(118,312)" stroke="#2563EB" stroke-width="1.8" fill="none">
        <polygon points="0,-20 17,-10 17,10 0,20 -17,10 -17,-10" fill="#EFF6FF"/>
        <circle cx="0" cy="0" r="9" stroke-dasharray="3,2"/>
        <line x1="17" y1="-10" x2="29" y2="-17"/><circle cx="32" cy="-19" r="3.5" fill="#E11D48" stroke="none"/>
        <line x1="-17" y1="10" x2="-29" y2="17"/><circle cx="-32" cy="19" r="3.5" fill="#0D9488" stroke="none"/>
      </g>
      <text x="118" y="370" text-anchor="middle" class="h2">Descriptors (<tspan class="math">D</tspan>)</text>
      <text x="118" y="388" text-anchor="middle" class="small">Chemical structure</text>
      <text x="118" y="403" text-anchor="middle" class="small">RDKit / Morgan features</text>

      <!-- Card 2: MoLFormer-XL M -->
      <rect x="210" y="258" width="160" height="168" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <!-- Token strip icon -->
      <g transform="translate(244,292)">
        <rect x="0" y="0" width="92" height="36" rx="5" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.2"/>
        <rect x="8" y="8" width="14" height="20" rx="2" fill="#4F46E5"/>
        <rect x="26" y="8" width="14" height="20" rx="2" fill="#6366F1"/>
        <rect x="44" y="8" width="14" height="20" rx="2" fill="#818CF8"/>
        <rect x="62" y="8" width="22" height="20" rx="2" fill="#A5B4FC"/>
      </g>
      <text x="290" y="370" text-anchor="middle" class="h2">MoLFormer-XL (<tspan class="math">M</tspan>)</text>
      <text x="290" y="388" text-anchor="middle" class="small">Frozen SMILES</text>
      <text x="290" y="403" text-anchor="middle" class="small">Transformer embeddings</text>

      <!-- Card 3: Offline LLM L -->
      <rect x="38" y="438" width="160" height="168" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <!-- Document icon -->
      <g transform="translate(96,466)">
        <rect x="0" y="0" width="44" height="54" rx="4" fill="#FFF1F2" stroke="#E11D48" stroke-width="1.3"/>
        <line x1="8" y1="14" x2="36" y2="14" stroke="#E11D48" stroke-width="1.8"/>
        <line x1="8" y1="24" x2="36" y2="24" stroke="#FB7185" stroke-width="1.5"/>
        <line x1="8" y1="34" x2="28" y2="34" stroke="#FB7185" stroke-width="1.5"/>
        <line x1="8" y1="44" x2="32" y2="44" stroke="#FDA4AF" stroke-width="1.5"/>
      </g>
      <text x="118" y="550" text-anchor="middle" class="h2">Offline LLM (<tspan class="math">L</tspan>)</text>
      <text x="118" y="568" text-anchor="middle" class="small">Drug pharmacology text</text>
      <text x="118" y="583" text-anchor="middle" class="small">Qwen-MPNet embeddings</text>

      <!-- Card 4: COSMIC Gene G -->
      <rect x="210" y="438" width="160" height="168" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <!-- Gene heatmap grid icon -->
      <g transform="translate(263,468)">
        <rect x="0" y="0" width="54" height="50" rx="4" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.3"/>
        <rect x="5" y="5" width="13" height="12" fill="#0D9488"/><rect x="20" y="5" width="13" height="12" fill="#5EEAD4"/><rect x="35" y="5" width="14" height="12" fill="#14B8A6"/>
        <rect x="5" y="19" width="13" height="12" fill="#99F6E4"/><rect x="20" y="19" width="13" height="12" fill="#0F766E"/><rect x="35" y="19" width="14" height="12" fill="#2DD4BF"/>
        <rect x="5" y="33" width="13" height="12" fill="#14B8A6"/><rect x="20" y="33" width="13" height="12" fill="#CCFBF1"/><rect x="35" y="33" width="14" height="12" fill="#0D9488"/>
      </g>
      <text x="290" y="550" text-anchor="middle" class="h2">COSMIC Gene (<tspan class="math">G</tspan>)</text>
      <text x="290" y="568" text-anchor="middle" class="small">Cell line genomics</text>
      <text x="290" y="583" text-anchor="middle" class="small">Expression profiles</text>

      <!-- Bottom Pill -->
      <rect x="38" y="628" width="332" height="46" rx="23" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.4"/>
      <text x="204" y="655" text-anchor="middle" class="h2" style="fill:#1E3A8A">Train-Only Norm &amp; Ridge Orthogonalization</text>
    </g>
    """)

    # Connector A -> B
    svg.append('<line x1="384" y1="360" x2="416" y2="360" stroke="#334155" stroke-width="2.2" marker-end="url(#arr-dark)"/>')

    # =========================================================================
    # PANEL B: Strict Entity-Level OOD Splitting (x=420..780, y=24..696)
    # =========================================================================
    svg.append("""
    <g id="panel-b">
      <rect x="420" y="24" width="360" height="672" rx="12" fill="#F4FCFB" stroke="#99F6E4" stroke-width="1.5"/>
      <path d="M 420 36 Q 420 24 432 24 L 768 24 Q 780 24 780 36 L 780 64 L 420 64 Z" fill="#CCFBF1" stroke="#99F6E4" stroke-width="1.5"/>
      <rect x="434" y="33" width="22" height="22" rx="5" fill="#0D9488"/>
      <text x="445" y="48.5" text-anchor="middle" class="badge-txt">B</text>
      <text x="466" y="49" class="h1">Strict Entity-Level OOD Splitting</text>

      <!-- Top Badge -->
      <rect x="438" y="80" width="324" height="38" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.3"/>
      <text x="600" y="103.5" text-anchor="middle" class="h2" style="fill:#0F766E">3 Seeds (42, 123, 3407)  |  78 Evaluation Units</text>

      <!-- Cell-OOD Matrix Card -->
      <rect x="438" y="136" width="324" height="218" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="600" y="160" text-anchor="middle" class="h2">Cell-OOD (Unseen Cell Lines)</text>
      <!-- Matrix: Train block + Held-out columns -->
      <g transform="translate(476,184)">
        <text x="80" y="-6" text-anchor="middle" class="small" style="font-weight:600">Train Cell Lines</text>
        <text x="215" y="-6" text-anchor="middle" class="small" style="fill:#E11D48;font-weight:600">Unseen Cells</text>
        <text x="-10" y="75" text-anchor="middle" class="small" transform="rotate(-90,-10,75)">Drug Pairs</text>
        <!-- Train grid -->
        <rect x="0" y="4" width="160" height="136" rx="3" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.2"/>
        <path d="M 32 4 V 140 M 64 4 V 140 M 96 4 V 140 M 128 4 V 140 M 0 38 H 160 M 0 72 H 160 M 0 106 H 160" stroke="#93C5FD" stroke-width="0.9"/>
        <!-- Split dashed line -->
        <line x1="172" y1="0" x2="172" y2="144" stroke="#E11D48" stroke-width="1.5" stroke-dasharray="4,3"/>
        <!-- Held-out cols -->
        <rect x="184" y="4" width="62" height="136" rx="3" fill="#FFE4E6" stroke="#E11D48" stroke-width="1.2"/>
        <path d="M 215 4 V 140 M 184 38 H 246 M 184 72 H 246 M 184 106 H 246" stroke="#FDA4AF" stroke-width="0.9"/>
      </g>

      <!-- Drug-OOD Matrix Card -->
      <rect x="438" y="370" width="324" height="240" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="600" y="394" text-anchor="middle" class="h2">Drug-OOD (Overall / Single / Double Unseen)</text>
      <g transform="translate(490,418)">
        <text x="64" y="-6" text-anchor="middle" class="small" style="font-weight:600">Train Drugs</text>
        <text x="178" y="-6" text-anchor="middle" class="small" style="fill:#E11D48;font-weight:600">Unseen Drugs</text>
        <text x="-12" y="64" text-anchor="middle" class="small" transform="rotate(-90,-12,64)">Train Drugs</text>
        <!-- Train x Train -->
        <rect x="0" y="4" width="128" height="102" rx="3" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.2"/>
        <path d="M 32 4 V 106 M 64 4 V 106 M 96 4 V 106 M 0 38 H 128 M 0 72 H 128" stroke="#93C5FD" stroke-width="0.9"/>
        <text x="64" y="59" text-anchor="middle" class="small" style="fill:#1E3A8A;font-weight:600">Train Pairs</text>
        <!-- Single Unseen (Right) -->
        <rect x="140" y="4" width="76" height="102" rx="3" fill="#FEF3C7" stroke="#D97706" stroke-width="1.2"/>
        <text x="178" y="52" text-anchor="middle" class="small" style="fill:#92400E;font-weight:600">Single</text>
        <text x="178" y="66" text-anchor="middle" class="small" style="fill:#92400E;font-weight:600">Unseen</text>
        <!-- Single Unseen (Bottom-Left) -->
        <rect x="0" y="116" width="128" height="58" rx="3" fill="#FEF3C7" stroke="#D97706" stroke-width="1.2"/>
        <text x="64" y="149" text-anchor="middle" class="small" style="fill:#92400E;font-weight:600">Single Unseen Drug</text>
        <!-- Double Unseen (Bottom-Right) -->
        <rect x="140" y="116" width="76" height="58" rx="3" fill="#FFE4E6" stroke="#E11D48" stroke-width="1.2"/>
        <text x="178" y="142" text-anchor="middle" class="small" style="fill:#9F1239;font-weight:600">Double</text>
        <text x="178" y="156" text-anchor="middle" class="small" style="fill:#9F1239;font-weight:600">Unseen</text>
      </g>

      <!-- Bottom Pill -->
      <rect x="438" y="628" width="324" height="46" rx="23" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.4"/>
      <text x="600" y="655" text-anchor="middle" class="h2" style="fill:#115E59">Zero Entity Leakage Guarantee</text>
    </g>
    """)

    # Connector B -> C
    svg.append('<line x1="780" y1="360" x2="812" y2="360" stroke="#334155" stroke-width="2.2" marker-end="url(#arr-dark)"/>')

    # =========================================================================
    # PANEL C: SynAdapt Quad-Adaptive Pipeline (x=816..1176, y=24..696)
    # =========================================================================
    svg.append("""
    <g id="panel-c">
      <rect x="816" y="24" width="360" height="672" rx="12" fill="#F7F7FF" stroke="#A5B4FC" stroke-width="1.8"/>
      <path d="M 816 36 Q 816 24 828 24 L 1164 24 Q 1176 24 1176 36 L 1176 64 L 816 64 Z" fill="#E0E7FF" stroke="#A5B4FC" stroke-width="1.8"/>
      <rect x="830" y="33" width="22" height="22" rx="5" fill="#4F46E5"/>
      <text x="841" y="48.5" text-anchor="middle" class="badge-txt">C</text>
      <text x="862" y="49" class="h1">SynAdapt Quad-Adaptive Pipeline</text>

      <!-- 2x2 Adaptation Cards -->
      <!-- Adapt 1 -->
      <rect x="832" y="80" width="158" height="162" rx="8" fill="#FFFFFF" stroke="#C7D2FE" stroke-width="1.2"/>
      <text x="911" y="102" text-anchor="middle" class="h2">Orthogonal Modality</text>
      <text x="911" y="118" text-anchor="middle" class="eq-sm">(<tspan class="math">w</tspan><tspan dy="2" font-size="8">D</tspan><tspan dy="-2">, </tspan><tspan class="math">w</tspan><tspan dy="2" font-size="8">M</tspan><tspan dy="-2">, </tspan><tspan class="math">w</tspan><tspan dy="2" font-size="8">L</tspan><tspan dy="-2">)</tspan></text>
      <!-- 3 Sliders -->
      <g transform="translate(848,140)">
        <text x="0" y="4" class="eq-sm"><tspan class="math">w</tspan><tspan dy="2" font-size="8">D</tspan></text>
        <line x1="24" y1="0" x2="122" y2="0" stroke="#CBD5E1" stroke-width="3" stroke-linecap="round"/>
        <line x1="24" y1="0" x2="88" y2="0" stroke="#2563EB" stroke-width="3" stroke-linecap="round"/>
        <circle cx="88" cy="0" r="5" fill="#2563EB" stroke="#FFFFFF" stroke-width="1.5"/>

        <text x="0" y="34" class="eq-sm"><tspan class="math">w</tspan><tspan dy="2" font-size="8">M</tspan></text>
        <line x1="24" y1="30" x2="122" y2="30" stroke="#CBD5E1" stroke-width="3" stroke-linecap="round"/>
        <line x1="24" y1="30" x2="106" y2="30" stroke="#0D9488" stroke-width="3" stroke-linecap="round"/>
        <circle cx="106" cy="30" r="5" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.5"/>

        <text x="0" y="64" class="eq-sm"><tspan class="math">w</tspan><tspan dy="2" font-size="8">L</tspan></text>
        <line x1="24" y1="60" x2="122" y2="60" stroke="#CBD5E1" stroke-width="3" stroke-linecap="round"/>
        <line x1="24" y1="60" x2="54" y2="60" stroke="#E11D48" stroke-width="3" stroke-linecap="round"/>
        <circle cx="54" cy="60" r="5" fill="#E11D48" stroke="#FFFFFF" stroke-width="1.5"/>
      </g>

      <!-- Adapt 2 -->
      <rect x="1002" y="80" width="158" height="162" rx="8" fill="#FFFFFF" stroke="#C7D2FE" stroke-width="1.2"/>
      <text x="1081" y="102" text-anchor="middle" class="h2">Biological Bilinear FiLM</text>
      <text x="1081" y="118" text-anchor="middle" class="eq-sm">(<tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan><tspan dy="-2"> cellular modulation)</tspan></text>
      <!-- Interaction network icon -->
      <g transform="translate(1081,174)">
        <circle cx="-38" cy="-18" r="10" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.3"/>
        <text x="-38" y="-14.5" text-anchor="middle" class="eq-sm"><tspan class="math">h</tspan><tspan dy="2" font-size="7">G</tspan></text>
        <circle cx="-38" cy="24" r="10" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.3"/>
        <text x="-38" y="27.5" text-anchor="middle" class="eq-sm"><tspan class="math">d</tspan><tspan dy="2" font-size="7">b</tspan></text>
        <circle cx="4" cy="3" r="12" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.4"/>
        <text x="4" y="7" text-anchor="middle" class="h2" style="font-size:12px;fill:#4F46E5">⊗</text>
        <rect x="28" y="-11" width="38" height="28" rx="5" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.2"/>
        <text x="47" y="7" text-anchor="middle" class="small" style="fill:#0F766E;font-weight:600">FiLM</text>
        <line x1="-28" y1="-13" x2="-8" y2="-2" stroke="#334155" stroke-width="1.3"/>
        <line x1="-28" y1="19" x2="-8" y2="8" stroke="#334155" stroke-width="1.3"/>
        <line x1="16" y1="3" x2="26" y2="3" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
      </g>

      <!-- Adapt 3 -->
      <rect x="832" y="256" width="158" height="162" rx="8" fill="#FFFFFF" stroke="#C7D2FE" stroke-width="1.2"/>
      <text x="911" y="278" text-anchor="middle" class="h2">Epistemic Regime Gate</text>
      <text x="911" y="294" text-anchor="middle" class="eq-sm">(uncertainty gate <tspan class="math">β</tspan>)</text>
      <!-- Semicircle gauge -->
      <g transform="translate(911,366)">
        <path d="M -44 0 A 44 44 0 0 1 -15 -41" fill="none" stroke="#2563EB" stroke-width="10" stroke-linecap="butt"/>
        <path d="M -13 -42 A 44 44 0 0 1 15 -41" fill="none" stroke="#14B8A6" stroke-width="10" stroke-linecap="butt"/>
        <path d="M 17 -40 A 44 44 0 0 1 44 0" fill="none" stroke="#E11D48" stroke-width="10" stroke-linecap="butt"/>
        <line x1="0" y1="0" x2="22" y2="-30" stroke="#0F172A" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="5" fill="#0F172A"/>
        <text x="0" y="22" text-anchor="middle" class="eq"><tspan class="math">β</tspan> ∈ [0, 1]</text>
      </g>

      <!-- Adapt 4 -->
      <rect x="1002" y="256" width="158" height="162" rx="8" fill="#FFFFFF" stroke="#C7D2FE" stroke-width="1.2"/>
      <text x="1081" y="278" text-anchor="middle" class="h2">CohortProfile Priors</text>
      <text x="1081" y="294" text-anchor="middle" class="eq-sm">(<tspan class="math">λ</tspan><tspan dy="2" font-size="8">aux</tspan><tspan dy="-2">, </tspan><tspan class="math">β</tspan><tspan dy="2" font-size="8">0</tspan><tspan dy="-2"> closed form)</tspan></text>
      <!-- Prior curves -->
      <g transform="translate(1018,384)">
        <line x1="0" y1="0" x2="124" y2="0" stroke="#64748B" stroke-width="1.2" marker-end="url(#arr-dark)"/>
        <line x1="0" y1="0" x2="0" y2="-68" stroke="#64748B" stroke-width="1.2" marker-end="url(#arr-dark)"/>
        <path d="M 8 0 C 20 0, 26 -54, 40 -54 C 54 -54, 60 0, 74 0" fill="#DBEAFE" fill-opacity="0.6" stroke="#2563EB" stroke-width="1.6"/>
        <path d="M 46 0 C 62 0, 72 -34, 88 -34 C 104 -34, 112 0, 122 0" fill="#E0E7FF" fill-opacity="0.6" stroke="#4F46E5" stroke-width="1.6"/>
        <text x="40" y="-58" text-anchor="middle" class="eq-sm" style="fill:#1D4ED8"><tspan class="math">λ</tspan><tspan dy="2" font-size="7.5">aux</tspan></text>
        <text x="92" y="-39" text-anchor="middle" class="eq-sm" style="fill:#4338CA"><tspan class="math">β</tspan><tspan dy="2" font-size="7.5">0</tspan></text>
      </g>

      <!-- Downward flow arrow into Validation Ledger -->
      <line x1="996" y1="422" x2="996" y2="450" stroke="#4F46E5" stroke-width="2" marker-end="url(#arr-indigo)"/>

      <!-- Disjoint-Cell Validation Ledger -->
      <rect x="832" y="456" width="328" height="218" rx="8" fill="#FFFFFF" stroke="#4F46E5" stroke-width="1.4"/>
      <rect x="832" y="456" width="328" height="30" rx="8" fill="#EEF2FF"/>
      <text x="996" y="475.5" text-anchor="middle" class="h2" style="fill:#3730A3">Disjoint-Cell Validation Ledger</text>

      <!-- Stop Split -->
      <text x="914" y="508" text-anchor="middle" class="h2" style="font-size:11px">Stop Split</text>
      <text x="914" y="523" text-anchor="middle" class="small">Early Stop &amp; Platt</text>
      <g transform="translate(854,626)">
        <line x1="0" y1="0" x2="120" y2="0" stroke="#64748B" stroke-width="1.1"/>
        <line x1="0" y1="0" x2="0" y2="-82" stroke="#64748B" stroke-width="1.1"/>
        <path d="M 6 -72 Q 30 -16 112 -10" fill="none" stroke="#2563EB" stroke-width="1.8"/>
        <path d="M 10 -8 C 48 -8, 62 -68, 112 -72" fill="none" stroke="#0D9488" stroke-width="1.6" stroke-dasharray="4,2"/>
        <text x="60" y="16" text-anchor="middle" class="small">Val Loss / Calibration</text>
      </g>

      <!-- Vertical divider -->
      <line x1="996" y1="496" x2="996" y2="656" stroke="#E2E8F0" stroke-width="1.2" stroke-dasharray="3,3"/>

      <!-- Decision Split -->
      <text x="1078" y="508" text-anchor="middle" class="h2" style="font-size:11px">Decision Split</text>
      <text x="1078" y="523" text-anchor="middle" class="small">Selection &amp; 0.5× Damping</text>
      <g transform="translate(1018,626)">
        <line x1="0" y1="0" x2="120" y2="0" stroke="#64748B" stroke-width="1.1"/>
        <line x1="0" y1="0" x2="0" y2="-82" stroke="#64748B" stroke-width="1.1"/>
        <polyline points="6,-14 48,-14 48,-62 112,-62" fill="none" stroke="#4F46E5" stroke-width="1.8"/>
        <path d="M 56 -60 Q 78 -36 112 -28" fill="none" stroke="#E11D48" stroke-width="1.6" stroke-dasharray="3,2"/>
        <text x="60" y="16" text-anchor="middle" class="small">Threshold / Damping</text>
      </g>
    </g>
    """)

    # Connector C -> D
    svg.append('<line x1="1176" y1="360" x2="1208" y2="360" stroke="#334155" stroke-width="2.2" marker-end="url(#arr-dark)"/>')

    # =========================================================================
    # PANEL D: Multi-Dimensional Evaluation (x=1212..1576, y=24..696)
    # =========================================================================
    svg.append("""
    <g id="panel-d">
      <rect x="1212" y="24" width="364" height="672" rx="12" fill="#FFF8F9" stroke="#FECDD3" stroke-width="1.5"/>
      <path d="M 1212 36 Q 1212 24 1224 24 L 1564 24 Q 1576 24 1576 36 L 1576 64 L 1212 64 Z" fill="#FFE4E6" stroke="#FECDD3" stroke-width="1.5"/>
      <rect x="1226" y="33" width="22" height="22" rx="5" fill="#E11D48"/>
      <text x="1237" y="48.5" text-anchor="middle" class="badge-txt">D</text>
      <text x="1258" y="49" class="h1">Multi-Dimensional Evaluation</text>

      <!-- Mini-chart 1: Pareto Frontier -->
      <rect x="1228" y="80" width="164" height="296" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="1310" y="102" text-anchor="middle" class="h2" style="font-size:11px">Main AP &amp; Pareto</text>
      <text x="1310" y="117" text-anchor="middle" class="small">vs. 6 Baselines</text>
      <g transform="translate(1256,336)">
        <line x1="0" y1="0" x2="120" y2="0" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
        <line x1="0" y1="0" x2="0" y2="-190" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
        <text x="60" y="20" text-anchor="middle" class="small">Drug-OOD AP</text>
        <text x="-14" y="-95" text-anchor="middle" class="small" transform="rotate(-90,-14,-95)">Cell-OOD AP</text>
        <!-- Pareto frontier dashed arc -->
        <path d="M 18 -148 Q 86 -146 106 -52" fill="none" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="4,3"/>
        <!-- Baselines (real names only) -->
        <circle cx="38" cy="-126" r="4" fill="#64748B"/><text x="42" y="-114" class="small" style="font-size:8.5px">MatchMaker</text>
        <circle cx="66" cy="-98" r="4" fill="#0D9488"/><text x="58" y="-86" class="small" style="font-size:8.5px">Env-Syn</text>
        <circle cx="44" cy="-70" r="4" fill="#2563EB"/><text x="16" y="-57" class="small" style="font-size:8.5px">DeepSynergy</text>
        <circle cx="34" cy="-42" r="4" fill="#94A3B8"/><text x="42" y="-38" class="small" style="font-size:8.5px">CoSynLLM</text>
        <circle cx="22" cy="-22" r="4" fill="#94A3B8"/><text x="30" y="-18" class="small" style="font-size:8.5px">HIG-Syn</text>
        <!-- SynAdapt Star at top-right -->
        <polygon points="94,-164 97,-156 105,-156 99,-151 101,-143 94,-148 87,-143 89,-151 83,-156 91,-156" fill="#E11D48" stroke="#9F1239" stroke-width="0.8"/>
        <text x="86" y="-170" text-anchor="middle" class="h2" style="font-size:9.5px;fill:#BE123C">SynAdapt (Ours)</text>
      </g>

      <!-- Mini-chart 2: Ablation & Semantic Permutation -->
      <rect x="1402" y="80" width="158" height="296" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="1481" y="102" text-anchor="middle" class="h2" style="font-size:11px">Ablation &amp; Perm.</text>
      <text x="1481" y="117" text-anchor="middle" class="small">Stepwise AP Gain</text>
      <g transform="translate(1456,154)">
        <line x1="0" y1="0" x2="0" y2="188" stroke="#334155" stroke-width="1.2"/>
        <!-- Bars -->
        <text x="-6" y="24" text-anchor="end" class="small" style="font-weight:700;fill:#0F172A">SynAdapt</text>
        <rect x="1" y="10" width="88" height="22" rx="3" fill="#E11D48"/>

        <text x="-6" y="72" text-anchor="end" class="small">Full</text>
        <rect x="1" y="58" width="70" height="22" rx="3" fill="#4F46E5"/>

        <text x="-6" y="120" text-anchor="end" class="small">Direct</text>
        <rect x="1" y="106" width="56" height="22" rx="3" fill="#2563EB"/>

        <text x="-6" y="168" text-anchor="end" class="small">Base</text>
        <rect x="1" y="154" width="44" height="22" rx="3" fill="#94A3B8"/>
      </g>

      <!-- Mini-chart 3: Adaptation Telemetry -->
      <rect x="1228" y="392" width="332" height="282" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="1394" y="416" text-anchor="middle" class="h2">Adaptation Telemetry</text>
      <g transform="translate(1258,630)">
        <line x1="0" y1="0" x2="262" y2="0" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
        <line x1="0" y1="0" x2="0" y2="-182" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
        <text x="131" y="22" text-anchor="middle" class="small">Training Epochs</text>
        <!-- Curves -->
        <path d="M 4 -128 Q 70 -76 140 -122 T 250 -144" fill="none" stroke="#2563EB" stroke-width="2.2"/>
        <path d="M 4 -14 Q 60 -106 140 -104 T 250 -106" fill="none" stroke="#0D9488" stroke-width="2.2"/>
        <path d="M 4 -12 Q 70 -84 140 -70 T 250 -62" fill="none" stroke="#4F46E5" stroke-width="2.2"/>
        <path d="M 4 -10 Q 58 -58 128 -36 T 250 -24" fill="none" stroke="#E11D48" stroke-width="2.2"/>
        <!-- Labels -->
        <text x="256" y="-140" class="eq-sm" style="fill:#2563EB;font-weight:700"><tspan class="math">w</tspan><tspan dy="2" font-size="7.5">D</tspan></text>
        <text x="256" y="-102" class="eq-sm" style="fill:#0D9488;font-weight:700"><tspan class="math">w</tspan><tspan dy="2" font-size="7.5">M</tspan></text>
        <text x="256" y="-58" class="eq-sm" style="fill:#4F46E5;font-weight:700"><tspan class="math">w</tspan><tspan dy="2" font-size="7.5">L</tspan></text>
        <text x="256" y="-20" class="eq-sm" style="fill:#E11D48;font-weight:700"><tspan class="math">β</tspan></text>
      </g>
    </g>
    """)

    # =========================================================================
    # BOTTOM STRIP: Cross-Cohort Adaptive Profiles (x=24..1576, y=724..856)
    # =========================================================================
    svg.append("""
    <g id="bottom-strip">
      <rect x="24" y="724" width="1552" height="132" rx="12" fill="#FFFDF5" stroke="#FCD34D" stroke-width="1.5"/>
      <text x="800" y="749" text-anchor="middle" class="h1" style="fill:#92400E">Cross-Cohort Adaptive Profiles</text>

      <!-- Card 1: ALMANAC -->
      <rect x="44" y="762" width="484" height="78" rx="8" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.2"/>
      <g transform="translate(62,824)">
        <line x1="0" y1="0" x2="54" y2="0" stroke="#64748B" stroke-width="1.1"/>
        <line x1="0" y1="0" x2="0" y2="-40" stroke="#64748B" stroke-width="1.1"/>
        <path d="M 4 -4 C 18 -4, 24 -36, 48 -36" fill="none" stroke="#2563EB" stroke-width="2"/>
      </g>
      <text x="136" y="792" class="h2" style="fill:#1E3A8A">ALMANAC-COSMIC (0% mask → High <tspan class="math">β</tspan>)</text>
      <text x="136" y="814" class="body">Epistemic gate favors direct multimodal alignment</text>

      <!-- Card 2: ONEIL -->
      <rect x="558" y="762" width="484" height="78" rx="8" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.2"/>
      <g transform="translate(576,824)">
        <line x1="0" y1="0" x2="54" y2="0" stroke="#64748B" stroke-width="1.1"/>
        <line x1="0" y1="0" x2="0" y2="-40" stroke="#64748B" stroke-width="1.1"/>
        <path d="M 4 -6 Q 28 -14 48 -36" fill="none" stroke="#0D9488" stroke-width="2"/>
      </g>
      <text x="650" y="792" class="h2" style="fill:#115E59">ONEIL-COSMIC (38 drugs → Orthogonal LLM gain)</text>
      <text x="650" y="814" class="body">Complementary pharmacology text boosts unseen-drug AP</text>

      <!-- Card 3: DrugComb -->
      <rect x="1072" y="762" width="484" height="78" rx="8" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.2"/>
      <g transform="translate(1090,824)">
        <line x1="0" y1="0" x2="54" y2="0" stroke="#64748B" stroke-width="1.1"/>
        <line x1="0" y1="0" x2="0" y2="-40" stroke="#64748B" stroke-width="1.1"/>
        <path d="M 4 -2 C 14 -2, 20 -36, 28 -36 C 36 -36, 42 -2, 50 -2" fill="none" stroke="#D97706" stroke-width="2"/>
      </g>
      <text x="1164" y="792" class="h2" style="fill:#92400E">DrugComb (67.4% mask → High <tspan class="math">λ</tspan><tspan dy="2" font-size="8.5">aux</tspan><tspan dy="-2">)</tspan></text>
      <text x="1164" y="814" class="body">Closed-form CohortProfile priors stabilize sparse observations</text>
    </g>
    """)

    svg.append("</svg>")
    return "\n".join(svg)


def build_fig2() -> str:
    # Wide clean architecture diagram (1640 x 1060) with dedicated routing channels
    w, h = 1640, 1060
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    svg.append(COMMON_DEFS)
    svg.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>')

    # =========================================================================
    # ZONE 1: Adapt 1: Orthogonal Modality Adaptation (x=24..534, y=24..868)
    # =========================================================================
    svg.append("""
    <g id="adapt-1">
      <rect x="24" y="24" width="510" height="844" rx="14" fill="#F8FAFF" stroke="#93C5FD" stroke-width="1.6" stroke-dasharray="6,4"/>
      <rect x="40" y="38" width="478" height="34" rx="8" fill="#DBEAFE"/>
      <text x="279" y="60" text-anchor="middle" class="h1" style="fill:#1E3A8A">Adapt 1: Orthogonal Modality Adaptation</text>

      <!-- DRUG A TRACK (y=94..358) -->
      <text x="64" y="176" text-anchor="middle" class="h2" style="fill:#1E3A8A">Drug A</text>
      <!-- Mini benzene icon -->
      <g transform="translate(64,212)" stroke="#2563EB" stroke-width="1.5" fill="#EFF6FF">
        <polygon points="0,-16 14,-8 14,8 0,16 -14,8 -14,-8"/>
        <circle cx="0" cy="0" r="6" fill="none" stroke-dasharray="2,2"/>
      </g>

      <!-- D Descriptors (A) -->
      <rect x="136" y="96" width="168" height="34" rx="6" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.3"/>
      <text x="220" y="117" text-anchor="middle" class="h2">Descriptors (<tspan class="math">D</tspan>)</text>

      <!-- Frozen MoLFormer-XL (A) -->
      <polygon points="136,148 304,156 304,196 136,204" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.3"/>
      <text x="220" y="172" text-anchor="middle" class="h2" style="font-size:11px">❄ Frozen MoLFormer-XL (<tspan class="math">M</tspan>)</text>
      <text x="220" y="188" text-anchor="middle" class="small">SMILES Transformer</text>

      <!-- Orthogonal Projection Badge (A) -->
      <rect x="136" y="216" width="168" height="44" rx="6" fill="#FFFFFF" stroke="#64748B" stroke-width="1.1"/>
      <text x="220" y="233" text-anchor="middle" class="small" style="font-weight:600;fill:#0F172A">⊥ Train-Only Ridge Proj.</text>
      <text x="220" y="250" text-anchor="middle" class="eq-sm"><tspan class="math">L</tspan><tspan dy="2" font-size="8">⊥</tspan><tspan dy="-2"> = Norm(</tspan><tspan class="math">L</tspan> − [<tspan class="math">M</tspan>, 1]<tspan class="math">W</tspan>)</text>

      <!-- Frozen Qwen-MPNet (A) -->
      <polygon points="136,274 304,282 304,322 136,330" fill="#FFF1F2" stroke="#E11D48" stroke-width="1.3"/>
      <text x="220" y="298" text-anchor="middle" class="h2" style="font-size:11px">❄ Frozen Qwen-MPNet (<tspan class="math">L</tspan>)</text>
      <text x="220" y="314" text-anchor="middle" class="small">Drug Pharmacology Text</text>

      <!-- Input branching Drug A -> D, M, L -->
      <path d="M 88 212 H 112 V 113 H 134" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <path d="M 112 176 H 134" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <path d="M 112 212 V 302 H 134" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="220" y1="274" x2="220" y2="262" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
      <line x1="220" y1="204" x2="220" y2="214" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>

      <!-- Fusion Node A: Multiply + Sum + LN -->
      <circle cx="358" cy="176" r="14" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.6"/>
      <text x="358" y="180.5" text-anchor="middle" class="h2" style="fill:#2563EB">⊗</text>
      <circle cx="404" cy="176" r="13" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.4"/>
      <text x="404" y="180" text-anchor="middle" class="small" style="font-weight:700;fill:#1E3A8A">LN</text>
      <!-- Feature strip d_a -->
      <g transform="translate(432,166)">
        <rect x="0" y="0" width="14" height="20" fill="#2563EB"/><rect x="14" y="0" width="14" height="20" fill="#0D9488"/>
        <rect x="28" y="0" width="14" height="20" fill="#4F46E5"/><rect x="42" y="0" width="14" height="20" fill="#E11D48"/>
        <rect x="0" y="0" width="56" height="20" fill="none" stroke="#1E293B" stroke-width="1"/>
      </g>
      <text x="460" y="202" text-anchor="middle" class="eq"><tspan class="math">d</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2"> ∈ ℝ</tspan><tspan dy="-4" font-size="8" class="math">d</tspan></text>

      <!-- Connections D, M, L_perp -> Fusion A -->
      <path d="M 304 113 H 332 V 168 H 342" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="304" y1="176" x2="342" y2="176" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <path d="M 304 238 H 332 V 184 H 342" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="372" y1="176" x2="389" y2="176" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="417" y1="176" x2="430" y2="176" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>

      <!-- DECOUPLED GATING PILLS (CENTER OF ADAPT 1, y=384..512) -->
      <text x="64" y="422" text-anchor="middle" class="eq"><tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan></text>
      <text x="64" y="476" text-anchor="middle" class="h2" style="font-size:11px">ctx</text>

      <rect x="122" y="388" width="246" height="50" rx="8" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.4"/>
      <text x="245" y="408" text-anchor="middle" class="h2" style="fill:#0F766E">2-Way Simplex Gate</text>
      <text x="245" y="427" text-anchor="middle" class="eq-sm">(<tspan class="math">w</tspan><tspan dy="2" font-size="8">D</tspan><tspan dy="-2">, </tspan><tspan class="math">w</tspan><tspan dy="2" font-size="8">M</tspan><tspan dy="-2">) = softmax(MLP([</tspan><tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan><tspan dy="-2">; ctx]))</tspan></text>

      <rect x="122" y="454" width="246" height="50" rx="8" fill="#FFE4E6" stroke="#E11D48" stroke-width="1.4"/>
      <text x="245" y="474" text-anchor="middle" class="h2" style="fill:#9F1239">Bounded Orthogonal Text Gate</text>
      <text x="245" y="493" text-anchor="middle" class="eq-sm"><tspan class="math">w</tspan><tspan dy="2" font-size="8">L</tspan><tspan dy="-2"> = 0.25 · σ(MLP([</tspan><tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan><tspan dy="-2">; ctx]))</tspan></text>

      <!-- Inputs h_G, ctx into both gates -->
      <path d="M 82 418 H 120" fill="none" stroke="#0D9488" stroke-width="1.3" marker-end="url(#arr-teal)"/>
      <path d="M 98 418 V 470 H 120" fill="none" stroke="#0D9488" stroke-width="1.3" marker-end="url(#arr-teal)"/>
      <path d="M 82 472 H 106 V 426 H 120" fill="none" stroke="#E11D48" stroke-width="1.3" marker-end="url(#arr-rose)"/>
      <path d="M 106 472 V 484 H 120" fill="none" stroke="#E11D48" stroke-width="1.3" marker-end="url(#arr-rose)"/>

      <!-- Gating outputs cleanly routed to BOTH Drug A (⊗ at 358,176) and Drug B (⊗ at 358,644) -->
      <path d="M 368 413 H 384 V 256 H 358 V 192" fill="none" stroke="#0D9488" stroke-width="1.4" stroke-dasharray="4,2" marker-end="url(#arr-teal)"/>
      <path d="M 368 479 H 392 V 560 H 358 V 628" fill="none" stroke="#E11D48" stroke-width="1.4" stroke-dasharray="4,2" marker-end="url(#arr-rose)"/>
      <!-- Cross-branch dots so both gates feed both tracks -->
      <circle cx="384" cy="413" r="3" fill="#0D9488"/>
      <path d="M 384 413 V 552 H 358" fill="none" stroke="#0D9488" stroke-width="1.4" stroke-dasharray="4,2"/>
      <circle cx="392" cy="479" r="3" fill="#E11D48"/>
      <path d="M 392 479 V 264 H 358" fill="none" stroke="#E11D48" stroke-width="1.4" stroke-dasharray="4,2"/>

      <!-- DRUG B TRACK (y=564..828) -->
      <text x="64" y="644" text-anchor="middle" class="h2" style="fill:#1E3A8A">Drug B</text>
      <g transform="translate(64,680)" stroke="#2563EB" stroke-width="1.5" fill="#EFF6FF">
        <polygon points="0,-16 14,-8 14,8 0,16 -14,8 -14,-8"/>
        <circle cx="0" cy="0" r="6" fill="none" stroke-dasharray="2,2"/>
      </g>

      <rect x="136" y="564" width="168" height="34" rx="6" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.3"/>
      <text x="220" y="585" text-anchor="middle" class="h2">Descriptors (<tspan class="math">D</tspan>)</text>

      <polygon points="136,616 304,624 304,664 136,672" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.3"/>
      <text x="220" y="640" text-anchor="middle" class="h2" style="font-size:11px">❄ Frozen MoLFormer-XL (<tspan class="math">M</tspan>)</text>
      <text x="220" y="656" text-anchor="middle" class="small">SMILES Transformer</text>

      <rect x="136" y="684" width="168" height="44" rx="6" fill="#FFFFFF" stroke="#64748B" stroke-width="1.1"/>
      <text x="220" y="701" text-anchor="middle" class="small" style="font-weight:600;fill:#0F172A">⊥ Train-Only Ridge Proj.</text>
      <text x="220" y="718" text-anchor="middle" class="eq-sm"><tspan class="math">L</tspan><tspan dy="2" font-size="8">⊥</tspan><tspan dy="-2"> = Norm(</tspan><tspan class="math">L</tspan> − [<tspan class="math">M</tspan>, 1]<tspan class="math">W</tspan>)</text>

      <polygon points="136,742 304,750 304,790 136,798" fill="#FFF1F2" stroke="#E11D48" stroke-width="1.3"/>
      <text x="220" y="766" text-anchor="middle" class="h2" style="font-size:11px">❄ Frozen Qwen-MPNet (<tspan class="math">L</tspan>)</text>
      <text x="220" y="782" text-anchor="middle" class="small">Drug Pharmacology Text</text>

      <path d="M 88 680 H 112 V 581 H 134" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <path d="M 112 644 H 134" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <path d="M 112 680 V 770 H 134" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="220" y1="742" x2="220" y2="730" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
      <line x1="220" y1="672" x2="220" y2="682" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>

      <circle cx="358" cy="644" r="14" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.6"/>
      <text x="358" y="648.5" text-anchor="middle" class="h2" style="fill:#2563EB">⊗</text>
      <circle cx="404" cy="644" r="13" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.4"/>
      <text x="404" y="648" text-anchor="middle" class="small" style="font-weight:700;fill:#1E3A8A">LN</text>
      <g transform="translate(432,634)">
        <rect x="0" y="0" width="14" height="20" fill="#2563EB"/><rect x="14" y="0" width="14" height="20" fill="#0D9488"/>
        <rect x="28" y="0" width="14" height="20" fill="#4F46E5"/><rect x="42" y="0" width="14" height="20" fill="#E11D48"/>
        <rect x="0" y="0" width="56" height="20" fill="none" stroke="#1E293B" stroke-width="1"/>
      </g>
      <text x="460" y="670" text-anchor="middle" class="eq"><tspan class="math">d</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2"> ∈ ℝ</tspan><tspan dy="-4" font-size="8" class="math">d</tspan></text>

      <path d="M 304 581 H 332 V 636 H 342" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="304" y1="644" x2="342" y2="644" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <path d="M 304 706 H 332 V 652 H 342" fill="none" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="372" y1="644" x2="389" y2="644" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
      <line x1="417" y1="644" x2="430" y2="644" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
    </g>
    """)

    # =========================================================================
    # ZONE 2: Adapt 2: Biological Adaptation (x=566..1096, y=24..868)
    # =========================================================================
    svg.append("""
    <g id="adapt-2">
      <rect x="566" y="24" width="530" height="844" rx="14" fill="#F4FCFB" stroke="#5EEAD4" stroke-width="1.6" stroke-dasharray="6,4"/>
      <rect x="582" y="38" width="498" height="34" rx="8" fill="#CCFBF1"/>
      <text x="831" y="60" text-anchor="middle" class="h1" style="fill:#115E59">Adapt 2: Biological Adaptation</text>

      <!-- Cell Context h_G -->
      <rect x="706" y="92" width="250" height="58" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.4"/>
      <!-- Gene heatmap mini icon -->
      <g transform="translate(722,103)">
        <rect x="0" y="0" width="36" height="36" rx="4" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.1"/>
        <rect x="4" y="4" width="8" height="8" fill="#0D9488"/><rect x="14" y="4" width="8" height="8" fill="#5EEAD4"/><rect x="24" y="4" width="8" height="8" fill="#14B8A6"/>
        <rect x="4" y="14" width="8" height="8" fill="#99F6E4"/><rect x="14" y="14" width="8" height="8" fill="#0F766E"/><rect x="24" y="14" width="8" height="8" fill="#2DD4BF"/>
        <rect x="4" y="24" width="8" height="8" fill="#14B8A6"/><rect x="14" y="24" width="8" height="8" fill="#CCFBF1"/><rect x="24" y="24" width="8" height="8" fill="#0D9488"/>
      </g>
      <text x="854" y="116" text-anchor="middle" class="h2">Cell Context (COSMIC)</text>
      <text x="854" y="136" text-anchor="middle" class="eq"><tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan><tspan dy="-2"> ∈ ℝ</tspan><tspan dy="-4" font-size="8" class="math">d</tspan><tspan dy="2" font-size="7">G</tspan></text>

      <line x1="831" y1="150" x2="831" y2="174" stroke="#0D9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>

      <!-- Symmetric Bilinear Cellular Modulator + Residual FiLM -->
      <rect x="594" y="178" width="474" height="218" rx="10" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.5"/>
      <text x="831" y="201" text-anchor="middle" class="h2" style="fill:#0F766E">Symmetric Bilinear Cellular Modulator + Residual FiLM</text>

      <!-- Upper pathway -->
      <rect x="614" y="216" width="434" height="62" rx="7" fill="#F0FDFA" stroke="#99F6E4" stroke-width="1.2"/>
      <text x="831" y="238" text-anchor="middle" class="eq"><tspan class="math">e</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2"> = Bilinear(</tspan><tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan><tspan dy="-2">, </tspan><tspan class="math">d</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">)</tspan></text>
      <text x="831" y="262" text-anchor="middle" class="eq"><tspan class="math">u</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2"> = LN(</tspan><tspan class="math">d</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2"> ⊙ (1 + tanh(</tspan><tspan class="math">γ</tspan>(<tspan class="math">e</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">))) + </tspan><tspan class="math">β</tspan>(<tspan class="math">e</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">))</tspan></text>

      <!-- Middle badges -->
      <rect x="752" y="286" width="48" height="22" rx="11" fill="#CCFBF1" stroke="#0D9488" stroke-width="1"/>
      <text x="776" y="300.5" text-anchor="middle" class="small" style="font-weight:700;fill:#0F766E">FiLM</text>
      <rect x="810" y="286" width="48" height="22" rx="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1"/>
      <text x="834" y="300.5" text-anchor="middle" class="small" style="font-weight:700;fill:#1E3A8A">SiLU</text>
      <rect x="868" y="286" width="42" height="22" rx="11" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1"/>
      <text x="889" y="300.5" text-anchor="middle" class="small" style="font-weight:700;fill:#3730A3">⊙</text>

      <!-- Lower pathway -->
      <rect x="614" y="316" width="434" height="62" rx="7" fill="#F0FDFA" stroke="#99F6E4" stroke-width="1.2"/>
      <text x="831" y="338" text-anchor="middle" class="eq"><tspan class="math">e</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2"> = Bilinear(</tspan><tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan><tspan dy="-2">, </tspan><tspan class="math">d</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">)</tspan></text>
      <text x="831" y="362" text-anchor="middle" class="eq"><tspan class="math">v</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2"> = LN(</tspan><tspan class="math">d</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2"> ⊙ (1 + tanh(</tspan><tspan class="math">γ</tspan>(<tspan class="math">e</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">))) + </tspan><tspan class="math">β</tspan>(<tspan class="math">e</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">))</tspan></text>

      <!-- Connectors from d_a and d_b (Adapt 1) into Bilinear Modulator (Adapt 2) -->
      <path d="M 488 176 H 550 V 247 H 592" fill="none" stroke="#2563EB" stroke-width="2" marker-end="url(#arr-blue)"/>
      <path d="M 488 644 H 550 V 347 H 592" fill="none" stroke="#2563EB" stroke-width="2" marker-end="url(#arr-blue)"/>

      <line x1="831" y1="396" x2="831" y2="424" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>

      <!-- Permutation-Invariant Readout -->
      <rect x="594" y="428" width="474" height="58" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.4"/>
      <text x="831" y="450" text-anchor="middle" class="h2">Permutation-Invariant Readout</text>
      <text x="831" y="472" text-anchor="middle" class="eq">[<tspan class="math">d</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">+</tspan><tspan class="math">d</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">, |</tspan><tspan class="math">d</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">−</tspan><tspan class="math">d</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">|, </tspan><tspan class="math">u</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">+</tspan><tspan class="math">v</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">, |</tspan><tspan class="math">u</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">−</tspan><tspan class="math">v</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">|, </tspan><tspan class="math">u</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">⊙</tspan><tspan class="math">v</tspan><tspan dy="2" font-size="8">b</tspan><tspan dy="-2">, </tspan><tspan class="math">h</tspan><tspan dy="2" font-size="8">G</tspan><tspan dy="-2">]</tspan></text>

      <line x1="831" y1="486" x2="831" y2="514" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>

      <!-- 2-Layer GEGLU MLP (K=3 Ensemble) -->
      <rect x="698" y="518" width="266" height="62" rx="8" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.6"/>
      <text x="831" y="544" text-anchor="middle" class="h2" style="fill:#3730A3">2-Layer GEGLU MLP</text>
      <text x="831" y="564" text-anchor="middle" class="small" style="fill:#4338CA;font-weight:600">(K = 3 Deep Ensemble)</text>

      <!-- 3 Clean Heads: Direct Logit z_dir | Uncertainty sigma_epi | Aux y_aux -->
      <path d="M 831 580 V 600 H 662 V 622" fill="none" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-dark)"/>
      <line x1="831" y1="580" x2="831" y2="622" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-dark)"/>
      <path d="M 831 600 H 1000 V 622" fill="none" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-dark)"/>

      <!-- Head 1: Direct Logit -->
      <rect x="594" y="626" width="136" height="54" rx="8" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.4"/>
      <text x="662" y="648" text-anchor="middle" class="h2">Direct Logit</text>
      <text x="662" y="668" text-anchor="middle" class="eq"><tspan class="math">z</tspan><tspan dy="2" font-size="8">dir</tspan></text>

      <!-- Head 2: Uncertainty -->
      <rect x="763" y="626" width="136" height="54" rx="8" fill="#FFFFFF" stroke="#4F46E5" stroke-width="1.4"/>
      <text x="831" y="648" text-anchor="middle" class="h2">Uncertainty</text>
      <text x="831" y="668" text-anchor="middle" class="eq"><tspan class="math">σ</tspan><tspan dy="2" font-size="8">epi</tspan></text>

      <!-- Head 3: Aux -->
      <rect x="932" y="626" width="136" height="54" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.4"/>
      <text x="1000" y="648" text-anchor="middle" class="h2">Aux Head</text>
      <text x="1000" y="668" text-anchor="middle" class="eq"><tspan class="math">y</tspan><tspan dy="2" font-size="8">aux</tspan></text>

      <!-- Loss arrows from z_dir and y_aux -->
      <line x1="662" y1="680" x2="662" y2="778" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>
      <line x1="1000" y1="680" x2="1000" y2="778" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>

      <!-- Multi-Task Loss Box -->
      <rect x="594" y="782" width="474" height="64" rx="8" fill="#FFFBEB" stroke="#D97706" stroke-width="1.5"/>
      <text x="831" y="805" text-anchor="middle" class="h2" style="fill:#92400E">Multi-Task Loss</text>
      <text x="831" y="829" text-anchor="middle" class="eq">ℒ<tspan dy="2" font-size="8">total</tspan><tspan dy="-2"> = ℒ</tspan><tspan dy="2" font-size="8">BCE</tspan><tspan dy="-2"> + </tspan><tspan class="math">λ</tspan><tspan dy="2" font-size="8">aux</tspan><tspan dy="-2">ℒ</tspan><tspan dy="2" font-size="8">Huber</tspan><tspan dy="-2"> + ℒ</tspan><tspan dy="2" font-size="8">rank</tspan><tspan dy="-2"> + 0.005 𝔼[</tspan><tspan class="math">w</tspan><tspan dy="2" font-size="8">L</tspan><tspan dy="-6" font-size="8">2</tspan><tspan dy="4">]</tspan></text>
    </g>
    """)

    # =========================================================================
    # ZONE 3: Adapt 3: Epistemic Regime Adaptation (x=1128..1616, y=24..868)
    # =========================================================================
    svg.append("""
    <g id="adapt-3">
      <rect x="1128" y="24" width="488" height="844" rx="14" fill="#F7F7FF" stroke="#A5B4FC" stroke-width="1.6" stroke-dasharray="6,4"/>
      <rect x="1144" y="38" width="456" height="34" rx="8" fill="#E0E7FF"/>
      <text x="1372" y="60" text-anchor="middle" class="h1" style="fill:#3730A3">Adapt 3: Epistemic Regime Adaptation</text>

      <!-- Telemetry inputs at top of Epistemic Regime Gate -->
      <text x="1238" y="114" text-anchor="middle" class="h2" style="font-size:11px">ctx</text>
      <text x="1310" y="114" text-anchor="middle" class="eq"><tspan class="math">σ</tspan><tspan dy="2" font-size="8">epi</tspan></text>
      <text x="1396" y="114" text-anchor="middle" class="eq">|<tspan class="math">z</tspan><tspan dy="2" font-size="8">dir</tspan><tspan dy="-2"> − </tspan><tspan class="math">z</tspan><tspan dy="2" font-size="8">base</tspan><tspan dy="-2">|</tspan></text>
      <text x="1486" y="114" text-anchor="middle" class="eq">|<tspan class="math">z</tspan><tspan dy="2" font-size="8">base</tspan><tspan dy="-2">|</tspan></text>

      <line x1="1238" y1="124" x2="1238" y2="162" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>
      <line x1="1310" y1="124" x2="1310" y2="162" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>
      <line x1="1396" y1="124" x2="1396" y2="162" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>
      <line x1="1486" y1="124" x2="1486" y2="162" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>

      <!-- Epistemic Regime Gate Card -->
      <rect x="1196" y="166" width="352" height="96" rx="10" fill="#FFFFFF" stroke="#4F46E5" stroke-width="1.6"/>
      <text x="1372" y="200" text-anchor="middle" class="h1" style="font-size:13.5px;fill:#3730A3">Epistemic Regime Gate</text>
      <text x="1372" y="232" text-anchor="middle" class="eq" style="font-size:13px"><tspan class="math">β</tspan> = σ(MLP<tspan dy="2" font-size="9">reg</tspan><tspan dy="-2">(</tspan><tspan class="math">e</tspan>) + <tspan class="math">b</tspan><tspan dy="2" font-size="9">reg</tspan><tspan dy="-2">)</tspan></text>

      <!-- Frozen Symmetric BaseTower -->
      <polygon points="1246,316 1498,316 1474,412 1270,412" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
      <text x="1372" y="352" text-anchor="middle" class="h2" style="fill:#1E3A8A">❄ 🔒 Frozen Symmetric BaseTower</text>
      <text x="1372" y="376" text-anchor="middle" class="body" style="fill:#1D4ED8">(DSN + SPN Backbone)</text>

      <line x1="1372" y1="412" x2="1372" y2="454" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr-blue)"/>

      <!-- Platt Calibration -->
      <rect x="1238" y="458" width="268" height="62" rx="8" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.4"/>
      <text x="1372" y="482" text-anchor="middle" class="h2">Platt Calibration</text>
      <text x="1372" y="505" text-anchor="middle" class="eq"><tspan class="math">z</tspan><tspan dy="2" font-size="8">base</tspan><tspan dy="-2"> = </tspan><tspan class="math">a</tspan><tspan dy="2" font-size="8">0</tspan><tspan dy="-2"> · </tspan><tspan class="math">b</tspan> + <tspan class="math">c</tspan><tspan dy="2" font-size="8">0</tspan></text>

      <line x1="1372" y1="520" x2="1372" y2="574" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arr-blue)"/>

      <!-- Fusion Node (+) -->
      <circle cx="1372" cy="602" r="24" fill="#FFFFFF" stroke="#4F46E5" stroke-width="2"/>
      <text x="1372" y="610" text-anchor="middle" class="h1" style="font-size:24px;fill:#4F46E5">+</text>
      <text x="1488" y="596" text-anchor="middle" class="eq"><tspan class="math">z</tspan><tspan dy="2" font-size="8">k</tspan><tspan dy="-2"> = </tspan><tspan class="math">β</tspan> · <tspan class="math">z</tspan><tspan dy="2" font-size="8">dir</tspan></text>
      <text x="1488" y="616" text-anchor="middle" class="eq">+ (1 − <tspan class="math">β</tspan>) · <tspan class="math">z</tspan><tspan dy="2" font-size="8">base</tspan></text>

      <!-- Route beta from Epistemic Regime Gate cleanly along left side of BaseTower to (+) -->
      <path d="M 1196 214 H 1164 V 592 H 1344" fill="none" stroke="#4F46E5" stroke-width="1.8" marker-end="url(#arr-indigo)"/>
      <text x="1178" y="410" class="eq" style="fill:#4F46E5;font-weight:700"><tspan class="math">β</tspan></text>

      <!-- CLEAN ROUTING OF z_dir FROM ADAPT 2 -> (+) WITHOUT CROSSING ANY BOX OR TEXT -->
      <!-- Branches from z_dir stem at (662, 728), travels cleanly through open horizontal corridor y=728 -> x=1192 -> y=612 -> (+) -->
      <circle cx="662" cy="728" r="3.5" fill="#2563EB"/>
      <path d="M 662 728 H 1192 V 612 H 1344" fill="none" stroke="#2563EB" stroke-width="2" marker-end="url(#arr-blue)"/>
      <text x="1112" y="720" text-anchor="middle" class="eq" style="fill:#1D4ED8;font-weight:700"><tspan class="math">z</tspan><tspan dy="2" font-size="8">dir</tspan></text>

      <!-- Synergy Prediction Output -->
      <line x1="1372" y1="626" x2="1372" y2="692" stroke="#E11D48" stroke-width="2.2" marker-end="url(#arr-rose)"/>
      <rect x="1226" y="698" width="292" height="122" rx="10" fill="#FFF1F2" stroke="#E11D48" stroke-width="1.6"/>
      <!-- Mini bar chart icon -->
      <g transform="translate(1332,714)">
        <line x1="0" y1="42" x2="80" y2="42" stroke="#64748B" stroke-width="1.3"/>
        <rect x="8" y="24" width="12" height="18" rx="2" fill="#94A3B8"/>
        <rect x="26" y="14" width="12" height="28" rx="2" fill="#4F46E5"/>
        <rect x="44" y="20" width="12" height="22" rx="2" fill="#0D9488"/>
        <rect x="62" y="6" width="12" height="36" rx="2" fill="#E11D48"/>
      </g>
      <text x="1372" y="782" text-anchor="middle" class="h1" style="font-size:13.5px;fill:#9F1239">Synergy Prediction</text>
      <text x="1372" y="804" text-anchor="middle" class="eq" style="font-size:13px"><tspan class="math">p</tspan><tspan dy="2" font-size="9">syn</tspan><tspan dy="-2"> = σ(</tspan><tspan class="math">z</tspan><tspan dy="2" font-size="9">k</tspan><tspan dy="-2">)</tspan></text>
    </g>
    """)

    # =========================================================================
    # ZONE 4: Adapt 4: Cohort-Quality Adaptation (Bottom Right, x=566..1616, y=902..1036)
    # =========================================================================
    svg.append("""
    <g id="adapt-4">
      <rect x="566" y="902" width="1050" height="134" rx="14" fill="#FFFDF5" stroke="#F59E0B" stroke-width="1.6" stroke-dasharray="6,4"/>
      <text x="1091" y="932" text-anchor="middle" class="h1" style="fill:#92400E">Adapt 4: Cohort-Quality Adaptation (CohortProfile — Zero-Tuning Closed Form)</text>

      <text x="720" y="968" text-anchor="end" class="eq"><tspan class="math">r</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> (Mask Rate)</tspan></text>
      <text x="720" y="1002" text-anchor="end" class="eq"><tspan class="math">n</tspan><tspan dy="2" font-size="8">d</tspan><tspan dy="-2"> (Drug Count)</tspan></text>
      <line x1="732" y1="964" x2="774" y2="964" stroke="#D97706" stroke-width="1.6" marker-end="url(#arr-amber)"/>
      <line x1="732" y1="998" x2="774" y2="998" stroke="#D97706" stroke-width="1.6" marker-end="url(#arr-amber)"/>

      <rect x="780" y="950" width="330" height="62" rx="8" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5"/>
      <text x="945" y="987" text-anchor="middle" class="eq" style="font-size:14px"><tspan class="math">S</tspan> = min(1, <tspan class="math">n</tspan><tspan dy="2" font-size="9">d</tspan><tspan dy="-2"> / 60) · (1 − </tspan><tspan class="math">r</tspan><tspan dy="2" font-size="9">u</tspan><tspan dy="-2">)</tspan></text>

      <!-- Upward dashed arrow lambda_aux -> Multi-Task Loss -->
      <line x1="831" y1="902" x2="831" y2="850" stroke="#D97706" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arr-amber)"/>
      <text x="854" y="882" class="eq" style="fill:#B45309;font-weight:700"><tspan class="math">λ</tspan><tspan dy="2" font-size="8">aux</tspan></text>

      <!-- Rightward + Upward dashed arrow beta_0 -> b_reg into Epistemic Regime Gate -->
      <path d="M 1110 981 H 1584 V 214 H 1552" fill="none" stroke="#D97706" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arr-amber)"/>
      <rect x="1478" y="870" width="90" height="24" rx="5" fill="#FFFDF5"/>
      <text x="1523" y="886" text-anchor="middle" class="eq" style="fill:#B45309;font-weight:700"><tspan class="math">β</tspan><tspan dy="2" font-size="8">0</tspan><tspan dy="-2"> → </tspan><tspan class="math">b</tspan><tspan dy="2" font-size="8">reg</tspan></text>
    </g>
    """)

    # =========================================================================
    # BOTTOM-LEFT: Symbol Legend (x=24..534, y=902..1036)
    # =========================================================================
    svg.append("""
    <g id="legend">
      <rect x="24" y="902" width="510" height="134" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.4" stroke-dasharray="5,3"/>
      <text x="44" y="930" class="h2">Symbol Legend</text>

      <text x="44" y="960" class="body"><tspan font-weight="700" fill="#4F46E5">+</tspan>  Weighted Sum</text>
      <text x="44" y="986" class="body"><tspan font-weight="700" fill="#0D9488">⊙</tspan>  Hadamard Product</text>
      <text x="44" y="1012" class="body"><tspan font-weight="700" fill="#2563EB">⊗</tspan>  Gated Modality Fusion</text>

      <text x="218" y="960" class="body"><tspan font-weight="700" fill="#0F172A">⊥</tspan>  Ridge Orthogonalization</text>
      <text x="218" y="986" class="body"><tspan font-weight="700" fill="#0F172A">σ</tspan>  Sigmoid Activation</text>
      <text x="218" y="1012" class="body"><tspan font-weight="700" fill="#1E3A8A">LN</tspan>  Layer Normalization</text>

      <text x="392" y="960" class="body">❄  Frozen Weights</text>
      <text x="392" y="986" class="body">🔒  Platt-Calibrated Base</text>
      <line x1="392" y1="1008" x2="424" y2="1008" stroke="#D97706" stroke-width="1.8" stroke-dasharray="4,2" marker-end="url(#arr-amber)"/>
      <text x="430" y="1012" class="body">CohortProfile Prior</text>
    </g>
    """)

    svg.append("</svg>")
    return "\n".join(svg)


if __name__ == "__main__":
    f1 = OUT_DIR / "Fig1_Experimental_Pipeline_v2.svg"
    f2 = OUT_DIR / "Fig2_SynAdapt_Architecture_v2.svg"
    f1.write_text(build_fig1(), encoding="utf-8")
    f2.write_text(build_fig2(), encoding="utf-8")
    print(f"Wrote {f1}")
    print(f"Wrote {f2}")
