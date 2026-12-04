# Audiobook (long-form) set

`RECORDINGS.json`: per recording the source URL, licence, title, channel, sha256 of the original download we used, the
16 kHz frame count and WAV sha256, the trim (keep the first N frames; only m_pather loses 2.46 s of outro), and the
book-text reference with its sha256. `pieces/`: the frozen VAD / energy / fixed pieces every model decoded (seconds).
`SPANS.json`: the frozen reference span (first .. last book word) of every recording, used by `bench/longform_score.py`.

Book texts (references) go to `$DATA_ROOT/longform/refs/{atithi,monihara,chander,pather}.txt`:
```bash
REPO=$PWD     # the repository root
mkdir -p $DATA_ROOT/longform/refs && cd $DATA_ROOT/longform/refs
$VLLM_ENV/bin/python $REPO/data/longform/fetch_ws.py "চাঁদের পাহাড়.djvu" 8 110 chander.txt      # bn.wikisource.org page range
$VLLM_ENV/bin/python $REPO/data/longform/fetch_ws.py "পথের পাঁচালী.djvu" 7 120 pather.txt
$VLLM_ENV/bin/python $REPO/data/longform/fetch_nltr.py 1906 atithi        # rabindra-rachanabali.nltr.org/node/<id>: the story's first page
$VLLM_ENV/bin/python $REPO/data/longform/fetch_nltr.py 2726 monihara
sha256sum *.txt    # compare with RECORDINGS.json; longform_score.py also checks the word count of every book
```
The two Tagore stories are fetched from the Rabindra Rachanabali site by the node id of the story's first page
(অতিথি 1906, মণিহারা 2726); the script follows the site's next-page links to the end of the story. Wikisource
pages can be edited upstream: if a sha256 differs, the spans may no longer line up and `longform_score.py` refuses to
score (word count check).
