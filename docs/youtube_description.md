# YouTube Title Options & Ready-to-Paste Description

---

## Title Options (Pick One)

1. **Beating Brock in Pokemon Red With 659 Hand-Written Weights (Zero Training)**
2. **I Hand-Wrote a 659-Parameter Neural Network to Play Pokemon Red (No Training)**
3. **Playing Pokemon Red With a 2.57 KB Transformer — Zero Machine Learning**

*(Option 1 is the cleanest Peter Whidden-style match: immediately concrete, understated, curious, and pairs cleanly with the `0% TRAINING / 659 PARAMS / 2.57 KB • BEATS BROCK` thumbnail.)*

---

## Ready-to-Paste YouTube Description

```text
What happens if you take a hand-written, zero-training maze-solving transformer and drop it into a local Game Boy emulator running 1996 Pokemon Red?

Code & weights (MIT License):
https://github.com/swarmt/zero-training-pokemon-transformer

To be completely clear up front: this is NOT machine learning. Zero training happens here — zero gradient steps, zero optimizers, zero calls to .backward(). It runs inside standard PyTorch attention and ReLU layers, except every single weight is constructed analytically by hand using Weight-Space Programming (659 dense parameters total, 174 non-zero weights, 2.57 KB in float32).

We also aren't claiming it discovers Pokemon from raw pixels like Peter Whidden's reinforcement learning project (which is a much harder problem). Our emulator harness reads clean, strictly read-only Game Boy RAM, supplies one high-level destination coordinate per map so Red knows which door to head for, and handles basic dialogue/menu button taps. Within those boundaries, all navigation on any grid/map and all battle decisions across Gen 1 matchups run purely through the frozen 659 weights — and weirdly enough, Squirtle, Bulbasaur, and even Charmander all get past Brock on the exact same frozen file.

Model breakdown:
- Overworld brain (LoopedBFSTransformer): 394 dense params (69 non-zero, 1.54 KB) — 4-head Multi-Query Attention + 4-neuron ReLU FFN executing exact Breadth-First Search on full decoded WRAM maps (48x34 Viridian Forest = 1,632 tokens, 133-step path solved in ~23 ms on CUDA, 0 breadcrumbs).
- Battle brain (BattleMLP): 265 dense params (105 non-zero, 1.04 KB) — full 15x15 Gen 1 type chart in log2 space + 1.5x STAB + move power + 0-PP mask + 2-neuron ReLU Potion heal gate at 35% HP.

Chapters:
00:00 Cold Open: 659 Weights, Zero Training
00:46 Looped Weight-Space Programming & The Papers
01:45 How Self-Attention Becomes Breadth-First Search
03:01 Real Game Boy RAM & The Self-Audit
04:53 Tidying the Zeros (38.7x Smaller) & The 265-Param Battle Brain
06:10 Pewter Gym: Squirtle, Bulbasaur & Charmander on the Same Weights
07:22 Honest Limits & What's Next

Inspiration & Foundational Papers:
- Peter Whidden (2023), "Training AI to Play Pokemon with Reinforcement Learning":
  https://www.youtube.com/watch?v=DcYLT37ImBY
  https://github.com/PWhiddy/PokemonRedExperiments
- Mohamed Elsayed, Ahmed Heakl, Abdelrahman Shaker, Salman Khan & Fahad Shahbaz Khan, "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning" (LoopedWSP):
  https://github.com/mbzuai-oryx/LoopedWSP
- Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee & Dimitris Papailiopoulos (ICML 2023), "Looped Transformers as Programmable Computers"
- David Lindner, Janos Kramar, Sebastian Farquhar, Matthew Rahtz, Tom McGrath & Vladimir Mikulik (NeurIPS 2023, DeepMind), "Tracr: Compiled Transformers as a Laboratory for Interpretability"
- Gail Weiss, Yoav Goldberg & Eran Yahav (ICML 2021), "Thinking Like Transformers" (RASP)

Disclaimer:
This video is an independent educational research demonstration and is not affiliated with, endorsed by, or sponsored by Nintendo, Game Freak, or The Pokemon Company. No ROM files, BIOS files, or copyrighted game assets are distributed or shared anywhere in this repository or video; all footage was captured locally using a legally owned copy on a local Game Boy emulator.
```
