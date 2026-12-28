# Linear and k-NN dynamics [EXPERIMENTAL]

Do world models need deep learning to pass the benchmark? Two world models with no neural network give a lower bound: a ridge regression and a k-nearest-neighbour lookup on states (`modo_sim/neural/simple_dynamics.py`). If they rank and judge policies about as well as the trained networks, the benchmark does not separate deep models from trivial ones; if they do much worse, the gap is what the networks buy.

## The models

Both predict the change of the 11-D Push-T state over one 20 ms step from the state and the delta action. They are fitted with numpy only on the same Modo episodes the other world models train on (`chunk_*/episode_*.npz` from `training/generate_dataset.py`).

- **Ridge**: one linear map with an unregularised bias, fitted in closed form on standardised inputs (`--alpha`).
- **k-NN**: the mean change of the `k` nearest training transitions in standardised input space (`--k`). The stored training set is the model.

Each comes with two kinds of input (`--features`):

- **raw**: the state and the action as stored, in the world frame.
- **block**: everything in the block's own frame: the pusher relative to the block, the velocities and the action, rotated by minus the block's yaw. The prediction is rotated back. A push looks the same wherever the block is and however it is turned, so one training transition informs every place and angle. The workspace walls break this symmetry near the edges.

Two adapters: `SimpleDynamicsWM` for the image tracks reads the start state from the context frames with the standard pose reader (velocities by finite difference), as the PETS-style ensemble does. `SimpleDynamicsStateWM` for the state tracks starts from the true context state.

## Running it

```bash
python training/generate_dataset.py --policy random --episodes 1000 --out data/pusht_random
python training/train_simple_dynamics.py --model ridge --features block --data data/pusht_random \
    --out runs/simple/ridge_block.npz
python training/train_simple_dynamics.py --model knn --features block --k 8 --data data/pusht_random \
    --out runs/simple/knn_block.npz
MODO_SIMPLE_DYNAMICS_CKPT=runs/simple/knn_block.npz \
    modo-eval --track quick --world-model modo_sim.neural.simple_dynamics:SimpleDynamicsWM
MODO_SIMPLE_DYNAMICS_CKPT=runs/simple/knn_block.npz \
    modo-eval --track quick-state --world-model modo_sim.neural.simple_dynamics:SimpleDynamicsStateWM
```

The training script holds out the last tenth of the episodes and writes their one-step error next to the checkpoint (`<out>.json`). A k-NN checkpoint stores every training transition it is given; `--max-transitions` keeps a random subset.

## Limits

- A one-step model rolled out for a whole episode compounds its errors; nothing here is trained for multi-step accuracy.
- The k-NN search is brute force: its cost per step grows with the number of stored transitions.
- These models are for Push-T's 11-D state. They say nothing about how simple a model of images could be.
