# zerofiction
ZeroFiction - LLM agents for financial reports that don't make up numbers: every figure is verified against its source page

The project is at an early stage. For now the stack starts and the API answers `/health`; question answering is not there yet.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Docker](https://docs.docker.com/get-docker/) with Compose, `git` and `make`. uv installs the right Python version by itself.

1. Clone the repository:
   ```bash
   git clone https://github.com/highbrow-228/zerofiction.git
   cd zerofiction
   ```

2. Download the dataset, about 160 MB:
   ```bash
   make download
   ```

   > It puts the [FinanceBench](https://github.com/patronus-ai/financebench) questions and the 84 reports they refer to into `data/financebench/`. If the download stops halfway, run the command again: it skips the files you already have.

3. Start the services:
   ```bash
   make up
   ```
   > The first run creates the `.env` files from their examples. No API keys are needed at this stage.

4. Check that the API is up:
   ```bash
   curl http://localhost:8000/health
   ```
   > The answer is `{"status":"ok"}`. If the connection is refused, wait a few seconds and try again.

To stop everything, run `make down`. The data in the databases stays.

## Data and license

The code is under Apache 2.0. The reports are not stored in this repository. The evaluation questions in [`evals/datasets/golden_a`](evals/datasets/golden_a/README.md) come from FinanceBench and are under CC BY-NC 4.0, so they are for non-commercial use only.
