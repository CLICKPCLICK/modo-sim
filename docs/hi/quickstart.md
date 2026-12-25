# Modo: हिंदी में शुरुआत

यह पेज Modo के README के दो हिस्सों का हिंदी अनुवाद है: "एक मिनट में पूरी बात" और "Quickstart"। Code अंग्रेज़ी में ही है, ताकि आप उसे सीधे copy करके चला सकें। पूरा और नया विवरण [अंग्रेज़ी README](https://github.com/CLICKPCLICK/modo-sim#readme) और [वेबसाइट](https://clickpclick.github.io/modo-website/) पर है। नए शब्दों के लिए [glossary](../glossary.md) देखें।

## एक मिनट में पूरी बात

**World model** एक सीखा हुआ (learned) simulator है: उसे कैमरे के अभी के frames और एक action दो, और वह बताता है कि आगे क्या होगा। लोग world models से robot policies को सस्ते में परखना चाहते हैं, जैसे "मेरे दस checkpoints में सबसे अच्छा कौन है?", बिना हर बार असली robot चलाए।

यह तभी काम करता है जब world model policies को **सही तरह से परखे**। Modo यही जाँचता है, ऐसी जगह जहाँ सही जवाब पहले से ठीक-ठीक पता है, क्योंकि task MuJoCo physics में चलता है:

```mermaid
flowchart LR
  P[Same policies, same start states] --> A[MuJoCo physics: true score]
  P --> B[World model, closed loop: imagined score]
  A --> C[Compare: ranking, errors, bias]
  B --> C
```

हर नतीजे के साथ दो तुलना-बिंदु होते हैं। **Physics oracle** उसी pipeline से सटीक physics चलाता है, जिससे पता चलता है कि कोई भी model ज़्यादा से ज़्यादा कितना अच्छा कर सकता है। **Frozen world**, जिसमें block कभी हिलता ही नहीं, दिखाता है कि एक बेकार model कितना बुरा score करता है।

## Install

```bash
pip install modo-sim               # add "modo-sim[train]" for world models, policies and the benchmark
```

MuJoCo मुफ़्त और open source है और इसी install के साथ आ जाता है; कोई licence key या अलग setup नहीं चाहिए। Python 3.10 या नया, Linux, macOS या Windows ([Windows के लिए नोट्स](https://clickpclick.github.io/modo-website/windows/))।

Development के लिए, source से:

```bash
git clone https://github.com/CLICKPCLICK/modo-sim.git && cd modo-sim
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,train]"
pytest
```

## Quickstart (5 मिनट)

एक environment बनाइए, कुछ random actions चलाइए और देखिए कि block target को कितना ढकता है:

```python
import gymnasium as gym
import modo_sim  # registers the Modo tasks (table below)

env = gym.make("ModoPushT-v0", obs_mode="state")      # or "rgb_state" for 128x128 images
obs, info = env.reset(seed=42)
for _ in range(5):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["coverage"], info["is_success"])            # share of the target covered; success from 0.95
env.close()
```

`coverage` बताता है कि block ने target का कितना हिस्सा ढका है (0 से 1)। 0.95 या उससे ज़्यादा होने पर episode सफल (`is_success`) माना जाता है।

अब scripted expert को task हल करते देखिए:

```python
from modo_sim.experts import PushTExpert

env = gym.make("ModoPushT-v0", obs_mode="state")
obs, _ = env.reset(seed=0)
expert = PushTExpert(env.unwrapped.backend)            # plans with the true simulator state
for t in range(300):
    obs, _, terminated, truncated, info = env.step(expert(obs))
    if terminated or truncated:
        break
print(f"solved in {t + 1} steps, coverage {info['coverage']:.2f}")
```

Expert simulator की असली state देखकर योजना बनाता है, इसलिए वह लगभग हर seed पर task हल कर लेता है।

| Task | लक्ष्य | Action |
| --- | --- | --- |
| `ModoPushT-v0` | T आकार के block को धकेलकर target पर रखना | 2 संख्याएँ: pusher को 2 cm तक खिसकाना |
| `ModoPushL-v0` | यही काम L आकार के block के साथ | 2 |
| `ModoPushTPosts-v0` | चार स्थिर खंभों के बीच Push-T (contact ज़्यादा कठिन) | 2 |
| `ModoPushU-v0` | यही काम U आकार के block के साथ (अंदर की ओर मुड़ा आकार, जेब जैसे contacts) | 2 |
| `ModoPushTContact-v0` | Push-T, ज़्यादा सटीक घर्षण (elliptic friction cones और torsional friction) के साथ | 2 |
| `ModoPushTGoal-v0` | Push-T, हर reset पर target की नई random जगह | 2 |
| `ModoArmPushT-v0` | [EXPERIMENTAL] SO-ARM100 robot arm से चलने वाला Push-T | 2 |
| `ModoPickPlace-v1` | एक cube उठाकर platform पर रखना और छोड़ देना | 4: हाथ को x, y, z में हिलाना और gripper खोलना या बंद करना |

`ModoPickPlace-v0` सिर्फ़ 0.8.0 के नतीजे दोबारा चलाने के लिए registered है; नए काम में `v1` इस्तेमाल करें।

## आगे क्या करें

- [Colab notebook](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_quickstart.ipynb): लगभग 10 मिनट में expert rollout, dataset और एक छोटा Fidelity Benchmark।
- [अपना world model score करें](https://github.com/CLICKPCLICK/modo-sim#score-your-own-world-model): दो methods लिखिए और एक command चलाइए।
- [Glossary](../glossary.md): world model, policy, Spearman, MMRV जैसे शब्दों के आसान मतलब (अंग्रेज़ी में)।

दूसरी भाषाओं में अनुवाद का स्वागत है; हर भाषा के लिए अलग pull request भेजें।
