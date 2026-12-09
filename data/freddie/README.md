# Freddie Mac data (not included)

The default model is estimated on the **Non-Standard** version of the Freddie Mac Single-Family Loan-Level Dataset, the only one that contains ARMs. Freddie Mac's terms of use do not allow these files to be redistributed, so they are not in this repository.

## How to get them

1. Register (free) at <https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset>.
2. Download the Non-Standard historical files used in the project:
   - `historical_data_excl_2004.zip`
   - `historical_data_excl_2005.zip`
   - `historical_data_excl_2006.zip`
   - `historical_data_excl_2013.zip`

   Together they cover loans with a first payment in 2004–2007 and 2013–2014 (16 quarterly files).
3. Put the zips in this folder, still zipped. The reader (`armrisk/freddie.py`) opens them directly and unpacks the inner quarterly zips into `data/freddie/_unpacked/` on the first run.
