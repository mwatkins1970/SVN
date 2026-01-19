# Semantic Void Navigator: Technical Specification

## Overview

**Semantic Void Navigator** is a desktop application for exploring GPT-J's 4096-dimensional token embedding space. Users pilot a virtual "craft" through this space, observing how the model interprets their location via real-time definition tree generation. The interface evokes a spacecraft control panel with glitchcore cyborgist aesthetics, Art Nouveau organic flourishes, and Moebius-inspired cosmic wonder.

---

## Core Concepts

### The Space
- **Embedding Space**: GPT-J's 4096-dimensional space containing 50,257 token embeddings
- **Centroid**: Mean of all token embeddings (the "semantic origin")
- **Token Zone**: Hyperspherical shell at radius 0.9-1.1 from centroid (contains 95% of tokens)
- **The Void**: All points not occupied by token embeddings ("nokens")

### Navigation Modes
1. **Free Flight**: Manual navigation in any direction
2. **Radial Dive/Ascent**: Move toward/away from centroid along current ray
3. **Orbital**: Move tangentially, staying at fixed distance from centroid
4. **Journey Mode**: Interpolate along line segment between two tokens
5. **Teleport**: Jump directly to a named token's embedding

### The Definition Tree
At any location, GPT-J is prompted with `A typical definition of '<noken>' is "` and the model's token-by-token predictions form a branching tree based on top-k logits at each step.

---

## Architecture

### Technology Stack
- **Language**: Python 3.10+
- **GUI Framework**: PyQt6 (rich, cross-platform, good for custom rendering)
- **ML Backend**: PyTorch (CPU mode for V1)
- **Model**: GPT-J-6B via HuggingFace Transformers
- **Visualization**: Custom QPainter rendering for definition trees
- **Data Persistence**: JSON for bookmarks/settings

### Core Modules

```
semantic_void_navigator/
├── main.py                 # Application entry point
├── config.py               # Settings and constants
├── models/
│   ├── embedding_space.py  # GPT-J embeddings, centroid, distances
│   ├── navigator.py        # Position, velocity, navigation logic
│   └── definition_tree.py  # Tree generation and data structure
├── ui/
│   ├── main_window.py      # Main application window
│   ├── control_panel.py    # Navigation controls widget
│   ├── tree_view.py        # Definition tree renderer
│   ├── instruments.py      # Distance gauges, token radar, etc.
│   ├── journey_panel.py    # Inter-token journey controls
│   └── styles.py           # Aesthetic constants, colors, fonts
├── utils/
│   ├── geometry.py         # High-dimensional geometry helpers
│   ├── bookmarks.py        # Save/load locations
│   └── audio.py            # Optional: ambient sound effects
└── assets/
    ├── fonts/              # Custom fonts
    └── textures/           # Background textures, noise
```

---

## Detailed Component Specifications

### 1. Embedding Space Manager (`embedding_space.py`)

**Responsibilities:**
- Load GPT-J model and extract embeddings tensor [50257, 4096]
- Compute and cache centroid
- Provide distance calculations (to centroid, to any token, between points)
- Find k-nearest tokens to any point
- Generate definition for any embedding vector

**Key Methods:**
```python
class EmbeddingSpace:
    def __init__(self, model_name="EleutherAI/gpt-j-6b", device="cpu")
    def get_centroid(self) -> torch.Tensor
    def distance_to_centroid(self, point: torch.Tensor) -> float
    def distance_between(self, p1: torch.Tensor, p2: torch.Tensor) -> float
    def nearest_tokens(self, point: torch.Tensor, k: int) -> List[Tuple[str, float]]
    def get_token_embedding(self, token_string: str) -> torch.Tensor
    def normalize_to_radius(self, point: torch.Tensor, radius: float) -> torch.Tensor
    def generate_definition_tree(self, point: torch.Tensor, 
                                  top_k: int = 5,
                                  cumulative_prob_cutoff: float = 1e-6,
                                  max_depth: int = 12) -> DefinitionTree
```

**Definition Tree Generation Algorithm:**
1. Insert embedding at position 0 in the embeddings tensor (as a temporary "noken")
2. Construct prompt: `A typical definition of '<noken_token>' is "`
3. Run forward pass, get logits for next token
4. Take top-k tokens by probability
5. For each, recursively continue if cumulative probability > cutoff
6. Return tree structure with nodes containing (token, probability, children)

### 2. Navigator (`navigator.py`)

**Responsibilities:**
- Track current position in 4096-d space
- Handle movement with momentum/smoothing
- Implement navigation modes
- Manage journey interpolation state

**Key Properties:**
```python
class Navigator:
    position: torch.Tensor      # Current 4096-d position
    velocity: torch.Tensor      # For smooth movement
    
    # Navigation state
    mode: NavigationMode        # FREE, RADIAL, ORBITAL, JOURNEY
    normalize_mode: bool        # If True, constrain to current radius
    
    # Journey mode state
    journey_start: torch.Tensor
    journey_end: torch.Tensor
    journey_progress: float     # 0.0 to 1.0
```

**Movement Methods:**
```python
def move_radial(self, delta: float)      # Toward/away from centroid
def move_tangent(self, direction: torch.Tensor, delta: float)  # Orbital
def move_free(self, direction: torch.Tensor, delta: float)
def teleport_to_token(self, token_string: str)
def start_journey(self, token_a: str, token_b: str)
def update_journey(self, progress: float)
def apply_random_perturbation(self, magnitude: float)
```

### 3. Definition Tree (`definition_tree.py`)

**Data Structure:**
```python
@dataclass
class TreeNode:
    token: str
    token_id: int
    probability: float
    cumulative_probability: float
    depth: int
    children: List[TreeNode]
    
@dataclass  
class DefinitionTree:
    root: TreeNode
    total_nodes: int
    max_depth_reached: int
    generation_time: float
```

### 4. Main Window (`main_window.py`)

**Layout:**
```
┌─────────────────────────────────────────────────────────────────┐
│  SEMANTIC VOID NAVIGATOR                              [≡] [─] [×]│
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────────────────────────┐  ┌──────────────┐ │
│  │                                         │  │  INSTRUMENTS │ │
│  │                                         │  │              │ │
│  │         DEFINITION TREE VIEW            │  │ ◉ Radius     │ │
│  │                                         │  │   1.0234     │ │
│  │    (Main visualization canvas)          │  │              │ │
│  │                                         │  │ ◉ Nearest    │ │
│  │                                         │  │   tokens...  │ │
│  │                                         │  │              │ │
│  │                                         │  │ ◉ Mode       │ │
│  │                                         │  │   [FREE]     │ │
│  │                                         │  │              │ │
│  │                                         │  │ ◉ Normalize  │ │
│  │                                         │  │   [OFF]      │ │
│  └─────────────────────────────────────────┘  └──────────────┘ │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  CONTROL PANEL                                           │  │
│  │  [W/S: Radial] [A/D: Tangent] [Q/E: Tangent2] [SPACE: ⟳] │  │
│  │  Teleport: [_____________] [GO]  Journey: [___]→[___] [▶]│  │
│  │  Top-k: [5▼]  Prob cutoff: [1e-6]  [⚑ Bookmark] [📂 Load]│  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 5. Tree View Renderer (`tree_view.py`)

**Visual Design:**
- **Background**: Deep void black (#0a0a0f) with subtle noise texture and distant "star" particles
- **Tree Structure**: 
  - Horizontal flow (root on left, branches extend right)
  - Organic, slightly curved connecting lines (Bezier curves with subtle waviness)
  - Art Nouveau-inspired node decorations
- **Nodes**: 
  - Token text in elegant serif font (e.g., Cormorant Garamond)
  - Probability shown via opacity (log-scaled for visibility)
  - Subtle glow effect on high-probability paths
- **Color Palette**:
  - Primary: Teal/cyan (#00d4aa) for high-probability paths
  - Secondary: Gold (#d4a000) for medium probability
  - Tertiary: Deep purple (#8800d4) for low probability
  - Accent: Chromatic aberration effect on edges (RGB split)

**Probability-to-Opacity Mapping:**
```python
def prob_to_opacity(prob: float, min_opacity: float = 0.15) -> float:
    # Log scale to make differences visible
    # prob range roughly 0.001 to 0.9
    log_prob = math.log10(prob + 1e-10)  # -10 to ~0
    normalized = (log_prob + 10) / 10     # 0 to 1
    return min_opacity + (1 - min_opacity) * normalized
```

**Animation:**
- Tree rebuilds smoothly as position changes
- New branches "grow" in with eased animation
- Fading branches dissolve with particle effect

### 6. Instruments Panel (`instruments.py`)

**Displays:**
1. **Radial Distance Gauge**: 
   - Circular gauge showing distance from centroid
   - Token zone (0.9-1.1) highlighted
   - Current radius as digital readout
   
2. **Nearest Tokens Radar**:
   - List of 10 nearest tokens with distances
   - Visual "radar" showing relative positions
   
3. **Mode Indicator**:
   - Current navigation mode
   - Normalize toggle state
   
4. **Journey Progress** (when in journey mode):
   - Progress bar between token A and token B
   - Current interpolation percentage

5. **Position Hash**:
   - Short hash of current position (for sharing/reproducing locations)

### 7. Bookmarks (`bookmarks.py`)

**Data Structure:**
```python
@dataclass
class Bookmark:
    name: str
    description: str
    position: List[float]  # 4096 floats
    timestamp: str
    tags: List[str]
    
class BookmarkManager:
    def save(self, bookmark: Bookmark)
    def load_all(self) -> List[Bookmark]
    def delete(self, name: str)
    def export_json(self, path: str)
    def import_json(self, path: str)
```

---

## Aesthetic Specification

### Color Palette
```python
COLORS = {
    'void_black': '#0a0a0f',
    'void_deep': '#12121a',
    'panel_bg': '#1a1a24',
    'panel_border': '#2a2a3a',
    
    'teal_primary': '#00d4aa',
    'teal_glow': '#00ffcc',
    'gold_accent': '#d4a000',
    'gold_bright': '#ffc800',
    'purple_deep': '#8800d4',
    'purple_muted': '#6622aa',
    
    'text_primary': '#e0e0e8',
    'text_secondary': '#a0a0b0',
    'text_dim': '#606070',
    
    'danger': '#ff4466',
    'success': '#44ff88',
}
```

### Typography
- **Display/Headers**: "Cormorant Garamond" or "Playfair Display" (elegant serif)
- **Body/Labels**: "JetBrains Mono" or "Fira Code" (readable monospace)
- **Tree Tokens**: "Cormorant Garamond" italic for definition text

### Visual Effects
1. **Chromatic Aberration**: Subtle RGB split on UI edges (1-2px offset)
2. **Scan Lines**: Very subtle horizontal lines over tree view (5% opacity)
3. **Noise Texture**: Film grain overlay on backgrounds
4. **Glow Effects**: Bloom on high-probability tree paths
5. **Particle System**: Floating dust motes in void background

### Sounds (Optional, V2)
- Ambient drone that shifts based on distance from centroid
- Soft chime when entering token zone
- Glitch sounds when definitions become unstable

---

## Controls

### Keyboard
| Key | Action |
|-----|--------|
| W/S | Radial movement (toward/away from centroid) |
| A/D | Tangential movement (perpendicular to radial, axis 1) |
| Q/E | Tangential movement (perpendicular to radial, axis 2) |
| Space | Regenerate tree at current position |
| N | Toggle normalize mode |
| M | Cycle navigation mode |
| B | Create bookmark at current position |
| T | Open teleport dialog |
| J | Open journey dialog |
| 1-5 | Set top-k value |
| Esc | Cancel current operation / close dialogs |

### Mouse
- **Scroll wheel**: Radial movement
- **Click on token in tree**: Teleport to that token's embedding
- **Right-click on tree node**: Copy token string

---

## Performance Considerations

### CPU Mode Optimizations
1. **Lazy Loading**: Load model only when first definition requested
2. **Caching**: Cache recent definition trees (LRU cache, ~50 entries)
3. **Throttling**: Limit tree regeneration to max 1 per second during movement
4. **Progressive Rendering**: Show partial tree while computing deeper branches
5. **Background Threading**: Run model inference in separate thread

### Memory Management
- GPT-J requires ~24GB RAM for full model
- Consider using `torch.float16` to reduce to ~12GB
- Embeddings tensor alone is ~800MB

---

## V1 Milestone Features

### Must Have
- [ ] Load GPT-J embeddings
- [ ] Basic navigation (radial, teleport to token)
- [ ] Definition tree generation and display
- [ ] Distance-from-centroid display
- [ ] Nearest tokens display
- [ ] Normalize mode toggle
- [ ] Bookmarks (save/load)

### Should Have
- [ ] Journey mode (inter-token interpolation)
- [ ] Tangential navigation
- [ ] Adjustable top-k and probability cutoff
- [ ] Beautiful aesthetic styling

### Nice to Have
- [ ] Animated tree transitions
- [ ] Chromatic aberration effects
- [ ] Particle background
- [ ] Position hash for sharing

---

## Future Enhancements (V2+)

1. **Multi-Model Support**: Abstract embedding space interface for other models
2. **GPU Acceleration**: CUDA support for faster inference
3. **Web Version**: WebGL renderer + API backend for shared exploration
4. **Collaborative Mode**: See other users' positions in shared space
5. **Recording**: Record journeys as shareable videos
6. **3D Projection**: t-SNE/UMAP visualization of local neighborhood
7. **Audio Synthesis**: Sonification of position/definitions

---

## Development Phases

### Phase 1: Foundation (This Session)
- Project structure setup
- GPT-J model loading and embedding extraction
- Basic definition generation
- Simple terminal-based testing

### Phase 2: Core Navigation
- Navigator class with position tracking
- Radial and tangential movement
- Teleport functionality

### Phase 3: UI Shell
- PyQt6 main window
- Basic layout with placeholder panels
- Styling foundation

### Phase 4: Tree Visualization
- Definition tree renderer
- Probability-based styling
- Basic animations

### Phase 5: Instruments & Polish
- Distance gauges
- Nearest tokens display
- Bookmarks
- Final aesthetic polish

---

## Questions Resolved

| Question | Answer |
|----------|--------|
| Input method | Keyboard primary (WASD+QE), mouse scroll for radial |
| Bookmarks | Yes, with tags and descriptions |
| Teleport to token | Yes |
| Journey mode | Yes, smooth interpolation with progress display |
| Tree depth control | Cumulative probability cutoff (adjustable) |
| Top-k | Adjustable, default 5 |
| Tree updates | Real-time (throttled for performance) |
| Probability display | Opacity (log-scaled) |
| Platform | Desktop (PyQt6), CPU for V1 |
| Nearest tokens | 10 |
| Session persistence | Bookmarks saved, journey history not needed |
| GUI framework | Desktop (PyQt6), potential web version later |
| Aesthetic | Glitchcore + Art Nouveau + Moebius, readability priority |
| Normalize mode | Included in V1 |

---

*Specification Version 1.0 — Ready for implementation*
