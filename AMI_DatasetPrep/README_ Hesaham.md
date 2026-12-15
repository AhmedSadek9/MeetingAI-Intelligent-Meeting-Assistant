# MeetingAI — AMI Dataset Preparation

  AMI download, dataset split, clip extraction and manifests.

## Quick start

1. Unzip the project bundle and open `AMI_Dataset_Preparation.ipynb` in Jupyter or VS Code.
2. Install dependencies once: `pip install -r requirements.txt`.
3. Run the notebook cells from top to bottom. The download cell obtains the official AMI manual annotations v1.6.2 and the 60 required Edinburgh `Mix-Headset.wav` recordings. It resumes interrupted transfers where supported and skips files already downloaded.
4. The preparation cell produces paired clips, manifests, split IDs and an integrity report.

No AMI data need to be manually put into folders first. Make sure you have several GB of free space and a stable internet connection. The audio downloads are large and can take time.

## Download sources

- **Annotations:** official AMI manual annotations v1.6.2 ZIP from [AMI](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip).
- **Audio:** the project's downloader retrieves only the required 60 Mix-Headset recordings from a [Hugging Face mirror](https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all) because AMI's official audio host has intermittently returned HTTP 503. The mirror identifies the files as copies of the AMI corpus under CC BY 4.0. The downloader does not take the unrelated Hugging Face pre-chunked `edinburghcstr/ami` corpus.

The downloader stores raw files at `data/raw/audio/` and the three required annotation folders at `data/raw/annotations/{words,segments,corpusResources}/`.

## Fixed meeting-level split

- **Train:** ES2002, ES2005–ES2010, ES2012–ES2013, ES2015–ES2016 (44 meeting parts)
- **Validation:** ES2003, ES2011 (8 meeting parts)
- **Test:** ES2004, ES2014 (8 meeting parts)

All a–d parts of each session stay together. Do not use test references for training, tuning, checkpoint selection or decoding decisions.

## Outputs

`data/processed/` contains `clips/{train,validation,test}/`, one CSV manifest per split, `split_ids.json`, and `integrity_report.json`. Manifest columns include clip ID, meeting/speaker, meeting-relative timestamps, text, source WAV, clip path and source sample rate. The script excludes individual words whose timestamps overlap another speaker, splits clips around other-speaker interjections, and caps clips at 30 seconds. This keeps non-overlapping portions of longer turns instead of discarding the whole turn. Audio retains its source sample rate; shared runtime preprocessing performs the 16 kHz mono conversion.

## Standalone commands

```bash
pip install -r requirements.txt
python src/download_ami.py --raw-dir data/raw --workers 3
python src/prepare_ami.py --raw-dir data/raw --output-dir data/processed
python -m unittest discover -s tests -v
```

The dataset is licensed CC BY 4.0; include AMI attribution in the submission. The downloader's mirror source and provenance are documented in the script and this README.
## Google Colab

1. Upload `MeetingAI_DatasetPrep.zip` to the root of Google Drive (`MyDrive`).
2. Download `AMI_Dataset_Preparation.ipynb` from the project bundle and open/upload it in Colab.
3. Run the first code cell. It mounts Drive, extracts the ZIP to `/content/MeetingAI_DatasetPrep`, installs dependencies, and sets the project paths. Approve the Drive permission prompt.
4. Run the remaining cells in order, or choose **Runtime → Run all** after the first cell succeeds. The download step fetches about 3.5 GB of AMI inputs, then the preparation step creates the manifests and clips.
5. Colab storage is temporary. Copy or download anything you need from `/content/MeetingAI_DatasetPrep/data/processed/` before disconnecting. The complete clips are about 2.3 GB.
