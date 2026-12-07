# RegimeBench — Brand Identity & Color System Guidelines

**Version:** 1.0  
**Domain:** Quantitative Trading Infrastructure · AI Benchmark · Market Regime Taxonomy & Classification  
**Mark Concept:** Multi-Dimensional Isometric Lattice (`4×4×4` state-space cube + `2×2×2` classified regime voxel)

---

## 1. Logo Architecture & Symbolism

The **RegimeBench** logomark is built on exact 30° isometric projection geometry:

- **Outer `4×4×4` Isometric Lattice**: Represents the multi-dimensional market state space across orthogonal quantitative axes (e.g., **Trend / Macro**, **Volatility**, **Microstructure / Liquidity**).
- **Solid Classified Voxel (`2×2×2` front-upper octant)**: Represents a single discrete market regime isolated and classified by an AI model within the taxonomy.
- **7 Precision Vertex Nodes**: Anchor the coordinate boundaries and reinforce technical benchmark calibration.
- **Micro-Optical Favicon (`2×2×2`)**: At `16px–32px`, use `regimebench-favicon.svg` / `favicon.ico`, which simplifies the outer grid to `2×2×2` with bolder strokes for razor-sharp rendering in browser tabs and terminal badges.

---

## 2. Exported Logo Kit Inventory

All assets live inside `site/assets/brand/ (visual assets) and docs/brand/ (design tokens)`:

### Vector Master Files (`svg/`)
| File | Use Case |
|---|---|
| `svg/regimebench-icon-dark.svg` | Primary square app / GitHub org icon (dark badge) |
| `svg/regimebench-icon-light.svg` | Light-surface square badge icon |
| `svg/regimebench-icon-transparent-dark.svg` | Standalone transparent mark for dark backgrounds |
| `svg/regimebench-icon-transparent-light.svg` | Standalone transparent mark for light backgrounds |
| `svg/regimebench-icon-mono-dark.svg` | Pure white monochrome mark (dark / watermark use) |
| `svg/regimebench-icon-mono-light.svg` | Monochrome ink mark (LaTeX papers, B&W print) |
| `svg/regimebench-favicon.svg` | Micro-optimized `2×2×2` SVG favicon (`16–32px`) |
| `svg/regimebench-lockup-horizontal-dark.svg` | Primary horizontal logo on `#090D16` |
| `svg/regimebench-lockup-horizontal-transparent-dark.svg` | Horizontal lockup, transparent for dark navbars |
| `svg/regimebench-lockup-horizontal-light.svg` | Horizontal logo on `#F8FAFC` |
| `svg/regimebench-lockup-horizontal-transparent-light.svg` | Horizontal lockup, transparent for light docs/PDFs |
| `svg/regimebench-lockup-stacked-dark.svg` | Centered vertical lockup (hero sections, slides) |
| `svg/regimebench-lockup-stacked-light.svg` | Centered vertical lockup (light cover pages) |
| `svg/regimebench-social-card.svg` | `1280×640` GitHub Open Graph / social banner |

### High-DPI Raster & Web Assets (`png/`)
- Icons: `regimebench-icon-dark-1024.png`, `regimebench-icon-dark-512.png`, `regimebench-icon-light-1024.png`, `regimebench-icon-transparent-dark-1024.png`, `regimebench-icon-transparent-light-1024.png`, `regimebench-icon-mono-light-1024.png`
- Lockups (`@2x`): `regimebench-lockup-horizontal-dark-2x.png`, `regimebench-lockup-horizontal-light-2x.png`, `regimebench-lockup-horizontal-transparent-dark-2x.png`, `regimebench-lockup-horizontal-transparent-light-2x.png`, `regimebench-lockup-stacked-dark-2x.png`, `regimebench-lockup-stacked-light-2x.png`
- Social & Web: `regimebench-social-card-1280x640.png`, `apple-touch-icon-180x180.png`, `favicon-32x32.png`, `favicon-16x16.png`, `favicon.ico` (16/32/48px)

### Design Tokens (`tokens/`)
- `tokens/brand-tokens.css` — Drop-in CSS custom properties (`[data-theme="dark"]` & `[data-theme="light"]`)
- `tokens/brand-tokens.json` — Structured tokens for Figma, apps, and tooling
- `tokens/tailwind.config.snippet.js` — Tailwind CSS theme extension
- `tokens/matplotlib_palette.py` — Ready-to-import Python color dictionaries for Matplotlib / Plotly benchmark figures

---

## 3. Clear Space, Sizing & Usage Rules

- **Minimum Clear Space**: Maintain at least `0.25×` the icon height (`1` isometric voxel width) of unobstructed padding around the logomark and wordmark.
- **Minimum Sizes**:
  - Standard `4×4×4` mark: `≥ 36px` digital / `≥ 12mm` print.
  - Horizontal lockup: `≥ 140px` wide digital.
  - Below `36px` (`16px–32px`): Always switch to the simplified `2×2×2` `regimebench-favicon.svg` / `favicon.ico`.
- **Don'ts**:
  - Do not rotate, shear, or break the 30° isometric projection.
  - Do not change the three-facet lighting hierarchy of the classified voxel (Top brightest → Left mid-tone → Right deepest indigo).
  - Do not separate `Regime` and `Bench` with a space (`RegimeBench` is always CamelCase, single token).
  - Do not apply drop shadows, neon outer blurs, or bevels to the vector mark.

---

## 4. Typography System

### Wordmark Specification
- **Primary Typeface**: **Plus Jakarta Sans** (Google Fonts / Open Source)
- **Fallback Stack**: `'Plus Jakarta Sans', 'Inter', 'Avenir Next', -apple-system, BlinkMacSystemFont, sans-serif`
- **Treatment**:
  - **`Regime`**: SemiBold (`600`), primary foreground (`#F8FAFC` dark / `#0F172A` light)
  - **`Bench`**: Medium (`500`), secondary cool slate (`#94A3B8` dark / `#475569` light)
  - **Letter Spacing**: `-0.025em` (tight architectural kerning)

### Product, Docs & Research Typography Hierarchy
| Role | Font Family | Weights | Key Settings |
|---|---|---|---|
| **Display & Headings** | `Plus Jakarta Sans` | `600`, `700` | Tracking `-0.02em`, tight line-height `1.15` |
| **UI & Documentation Body** | `Inter` | `400`, `500`, `600` | Enable `font-variant-numeric: tabular-nums` for leaderboards |
| **Data, Metrics & Code** | `JetBrains Mono` | `400`, `500` | Regime codes (`R1`–`R5`), F1/MCC scores, latencies (`µs`), CLI |
| **Academic / LaTeX Papers** | `Libertinus Serif` or `Computer Modern` + `JetBrains Mono` | Regular / Bold | Pair with `svg/regimebench-icon-mono-light.svg` |

---

## 5. Color System & Schema Guidelines

### A. Brand Logo Accents (The Classified Voxel)
| Swatch | Name | Dark Mode Hex | Light Mode Hex | RGB (Dark) | Role |
|---|---|---|---|---|---|
| 🟦 | **Signal Cyan** | `#38BDF8` | `#38BDF8` (voxel) / `#0284C7` (text/UI) | `56, 189, 248` | Voxel top facet, active states, top-rank highlight |
| 🔷 | **Quant Azure** | `#0EA5E9` | `#0284C7` | `14, 165, 233` | Voxel front-left facet, primary buttons, focus rings |
| 🟪 | **Regime Indigo** | `#6366F1` | `#4F46E5` | `99, 102, 241` | Voxel front-right facet, AI model & secondary accents |

### B. Dark Surface Architecture (Primary — Terminal & Leaderboard)
| Token | Name | Hex | Role |
|---|---|---|---|
| `--rb-bg-canvas` | **Void Navy** | `#090D16` | Page background, primary logo canvas |
| `--rb-bg-surface` | **Obsidian Surface** | `#111827` | Cards, benchmark panels, navigation bars |
| `--rb-bg-elevated` | **Elevated Slate** | `#1A2333` | Table hover rows, popovers, code blocks |
| `--rb-border-subtle` | **Lattice Dim** | `#1E293B` | Subtle card outlines, ambient grids |
| `--rb-border-default` | **Lattice Hairline** | `#273549` | Dividers, table rules, secondary wireframe |
| `--rb-text-primary` | **Crisp White** | `#F8FAFC` | Headings, primary metrics, `Regime` wordmark |
| `--rb-text-secondary` | **Cool Platinum** | `#94A3B8` | Body copy, axis labels, `Bench` wordmark |
| `--rb-text-muted` | **Steel Slate** | `#64748B` | Captions, metadata, lower vertex nodes |

### C. Light Surface Architecture (Docs, Papers & Print)
| Token | Name | Hex | Role |
|---|---|---|---|
| `--rb-bg-canvas` | **Paper White** | `#F8FAFC` | Page background, light logo canvas |
| `--rb-bg-surface` | **Pure Surface** | `#FFFFFF` | Elevated cards, figure frames |
| `--rb-bg-elevated` | **Mist Tint** | `#F1F5F9` | Striped tables, inline code backgrounds |
| `--rb-border-default` | **Grid Rule** | `#CBD5E1` | Hairline borders, back wireframe lines |
| `--rb-text-primary` | **Deep Ink** | `#0F172A` | Primary text, headings, front wireframe |
| `--rb-text-secondary` | **Slate Ink** | `#475569` | Secondary copy, `Bench` wordmark |

### D. Semantic Market Regime Taxonomy Palette (Data Visualization)
Designed for **time-series regime shading**, **confusion matrices**, and **multi-model F1/accuracy charts**, preserving perceptual separation across both dark dashboards and printed academic PDFs:

| Code | Regime Class | Dark UI Hex | Light / Print Hex | Recommended Fill Opacity (Regime Shading) |
|---|---|---|---|---|
| `R1` | **Trend / Expansion** | `#10B981` | `#059669` | `14%` (`rgba(16, 185, 129, 0.14)`) |
| `R2` | **Mean-Reverting / Range** | `#38BDF8` | `#0284C7` | `14%` (`rgba(56, 189, 248, 0.14)`) |
| `R3` | **Low-Vol / Compression** | `#6366F1` | `#4F46E5` | `14%` (`rgba(99, 102, 241, 0.14)`) |
| `R4` | **High-Vol / Transition** | `#F59E0B` | `#D97706` | `16%` (`rgba(245, 158, 11, 0.16)`) |
| `R5` | **Crisis / Liquidity Shock** | `#F43F5E` | `#E11D48` | `16%` (`rgba(244, 63, 94, 0.16)`) |
| `R0` | **Unclassified / Neutral** | `#64748B` | `#64748B` | `10%` (`rgba(100, 116, 139, 0.10)`) |

### Contrast & Accessibility Check
- `#F8FAFC` on `#090D16` → **18.6:1** (WCAG AAA)
- `#94A3B8` on `#090D16` → **7.4:1** (WCAG AAA)
- `#38BDF8` on `#090D16` → **9.8:1** (WCAG AAA)
- `#0F172A` on `#F8FAFC` → **17.1:1** (WCAG AAA)
- `#0284C7` on `#F8FAFC` → **4.7:1** (WCAG AA for normal text & UI)


---

## Portal Configuration

The public `RegimeBench-Open` web portal operates strictly in **Light Theme** (`color-scheme: light`) using the Light Surface Architecture (`#F8FAFC` / `#FFFFFF` / `#F1F5F9`) and high-contrast Light Mode brand accents (`#0284C7`, `#0EA5E9`, `#4F46E5`) defined in `docs/brand/brand-tokens.css`.
