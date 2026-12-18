# NACF-LSTM

Just Another Combination.

Video captioning trainer in Python (PyTorch) supporting MSVD and MSRVTT with
multiple encoder/decoder architectures and COCO caption metrics (BLEU, METEOR,
ROUGE-L, CIDEr) via the vendored `pycocoevalcap`.

## Requirements

- Python 3.11+
- PyTorch and torchvision (unpinned; pip resolves a matching pair)
- See `requirements.txt` for the rest (`h5py`, `numpy`, `opencv-python`,
  `matplotlib`, `Pillow==13.0.0`, `tqdm`, `ipython`)

```bash
pip install -r requirements.txt
```

`Pillow==13.0.0` is required (fixes CVE-2026-128067).

## Layout

- `config.py` — hyperparameters and paths. Defines `Path` and `ConfigSALSTM`
  (all model settings live in configuration objects; edit these to switch
  model/dataset settings).
- `data.py` — `DataHandler` and `CustomDataset`; builds MSVD/MSRVTT annotation
  dictionaries, loads HDF5 appearance/motion/object features, and returns
  dataloaders.
- `dictionary.py` — `Vocabulary` (build, trim, save/load word mappings in `Saved/`).
- `utils.py` — `Utils` helpers: seeding, text normalization, masked NLL loss,
  COCO metric scoring.
- `evaluate.py` — `Evaluator`: greedy/beam decoding over a dataloader and
  metric evaluation.
- `models/` — implementations:
  - `models/SA_LSTM/model.py` — `SALSTM` (soft attention over appearance + motion)
  - `models/mean_pooling/model.py` — `MeanPooling`
  - `models/RecNet/model.py` — `RecNet`
  - `models/MARN/model.py` — `MARN`
  - `models/S2VT/model.py` — `S2VT` (decoding not yet implemented)
- `video_captioning.ipynb` — main entry point: vocabulary, dataloaders, model
  training loops, evaluation, and checkpoint loading.
- `Custom Caption Preprocess.ipynb` — exploratory caption/feature preprocessing
  and MSRVTT demo training.
- `MSRVTT/` — checked-in captions (`captions/*.json`, `category.txt`) and
  extracted HDF5 features (`features/*.hdf5`).
- `Saved/` — checked-in vocabulary pickles (model checkpoints are saved here too).
- `pycocoevalcap/` — vendored COCO caption metrics (do not edit).

`MSVD/` is gitignored and expected to be provided locally with the same
`captions/` + `features/` structure. Run notebooks from the repo root so imports
resolve.

## Usage

1. Install dependencies (Python 3.11+).
2. Place the dataset under `MSVD/` or use the checked-in `MSRVTT/` data.
3. Open `video_captioning.ipynb` from the repo root and run the cells for the
   model/dataset you want. Each section:
   - creates a config (`ConfigSALSTM`) and `Path`
   - loads or builds `Vocabulary`
   - creates `DataHandler`, dataloaders, model, and `Evaluator`
   - runs the training loop and prints greedy/beam metrics.

Example flow for SA-LSTM:

```python
import os
from config import Path, ConfigSALSTM
from dictionary import Vocabulary
from data import DataHandler
from evaluate import Evaluator
from utils import Utils
from models.SA_LSTM.model import SALSTM

cfg = ConfigSALSTM(opt_encoder=True)
cfg.dataset = 'msrvtt'  # or 'msvd'
path = Path(cfg, os.getcwd())

voc = Vocabulary(cfg)
voc.load()  # or build from annotations and voc.save()

data_handler = DataHandler(cfg, path, voc)
train_dset, val_dset, test_dset = data_handler.getDatasets()
train_loader, val_loader, test_loader = data_handler.getDataloader(
    train_dset, val_dset, test_dset)

model = SALSTM(voc, cfg, path)
evaluator = Evaluator(model, test_loader, path, cfg, data_handler.test_dict)

loss = model.train_epoch(train_loader, Utils())
print(evaluator.evaluate(Utils(), model, epoch=1, loss=loss))
```

Loading a full pickled model on torch >= 2.6 requires
`torch.load(path, weights_only=False)` (as done in `video_captioning.ipynb`).
