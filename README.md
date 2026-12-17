# FurFund

FurFund helps long-stay pets on PetFinder.my get seen, funded and adopted. It is an entry for the Kaggle hackathon "PetFinder.my - AI Fur Good".

- **Risk ranking:** a LightGBM model ranks listed pets by their chance of waiting 100+ days, so sponsors can see who needs help first.
- **Listing coach:** what-if tips for rescuers (more photos, no fee, a longer description), each checked against similar real listings.
- **Sponsor wall and guards:** sponsor money goes to the pets most at risk, with simple bot and card-testing guards.
- **Running cost:** the models run in the visitor's browser (`app/gbdt.js`), so there is no server to pay for.

**Live demo:** https://zakirkhanaleemi.github.io/furfund/app/

## What is here

| Folder | Contents |
| --- | --- |
| `notebook/` | The full modelling notebook (`furfund_models.ipynb`, built from `furfund_models.py`). It runs on Kaggle against the competition data. |
| `app/` | The static web app: `index.html` and a small gradient-boosting scorer in `gbdt.js`. |
| `tools/` | Helpers: synthetic data generator, notebook builder, donation-guard simulation, cost-per-adoption calculation, cover image scripts. |
| `media/` | Cover and card images. |

## Running it

The trained model is already in `app/furfund_model.json`. To rebuild it, run the notebook on Kaggle with the competition data attached and copy its `furfund_model.json` into `app/`. To run the app locally, serve the folder, for example `python3 -m http.server -d app 8000`, and open http://localhost:8000.

To try the pipeline without the competition data, generate synthetic listings with `python3 tools/make_synthetic.py <out_dir>` and point the notebook at them with `PF_INPUT=<out_dir>` (and `PF_OUT` for where the model file goes).

## Data

The PetFinder.my competition data is not included and must not be redistributed. Get it from the competition page on Kaggle.
