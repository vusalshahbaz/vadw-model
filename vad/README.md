# VAD Emotion Visualizer

Interactive 3D Valence-Arousal-Dominance affective space visualizer with an animated face expression.

**VAD** — валентность, возбуждение, доминирование.

## How to Run

No server, no dependencies, no install required.

### Option 1 — Shell script (easiest)
```bash
./run.sh
```

### Option 2 — Direct open
```bash
open vad_visualizer.html
```

### Option 3 — From any directory
```bash
bash "/Users/vusal/Documents/PhD process/Articles/SentimentCyberbullying/src/vad/run.sh"
```

## Features

- **VAD space** — Y-shaped oblique projection (Arousal ↑, Valence ↓→, Dominance ↓←) matching the standard representation in affective computing papers
- **Animated face** — eyes, brows, mouth, blush, and tears all respond to the three dimensions
- **Sliders** — continuous control over Valence, Arousal, and Dominance (0–1)
- **19 emotion presets** — Joy, Anger, Fear, Sadness, Disgust, Surprise, Calm, and more
- **Auto-classifier** — nearest-neighbour label updates in real time as you move the sliders

## VAD Dimensions

| Dimension | Low | High |
|-----------|-----|------|
| Valence   | Unpleasant / negative | Pleasant / positive |
| Arousal   | Calm / sleepy | Excited / alert |
| Dominance | Submissive / controlled | Dominant / in control |

## Reference

Russell, J. A., & Mehrabian, A. (1977). Evidence for a three-factor theory of emotions.
*Journal of Research in Personality*, 11(3), 273–294.
