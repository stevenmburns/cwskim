# Recordings

Real-band IQ from a Hermes-Lite 2, recorded with `cwskim hl2 --record`. The files are too large for the repository, so they are on Google Drive, where anyone with the link can download them. Drive first shows a page saying the file is too large to scan for viruses; download it from there.

All are 24-bit FLAC at 192 ksps, I on the left channel and Q on the right, exactly as the radio sent them. Each name gives the band, the receiver's centre frequency, the rate and the UTC start time, which is everything `file`, `score` and `replay` need. Reading FLAC needs the FLAC support in the `replay-radio` branch (PR #11) and `pip install -e '.[flac]'`.

```
cwskim file hl2_20m_14074000Hz_192k_20261209_190304Z.flac --text
cwskim score hl2_20m_14074000Hz_192k_20261209_190304Z.flac --rbn 20261209.zip
```

RBN's file for a day is at `https://data.reversebeacon.net/rbn_history/YYYYMMDD.zip`, once that UTC day is over.

## 2026-12-09, 19:03 UTC: 20 m during the CWT

| Band | File | Length | Bytes |
|---|---|---|---|
| 20 m | [`hl2_20m_14074000Hz_192k_20261209_190304Z.flac`](https://drive.google.com/file/d/1VS1Jc6s576r_71TojAMINH8kNCWTiBiK/view) | 633.5 s | 360,819,558 |

Recorded during the Wednesday 19:00 UTC session of the CWops CWT mini-test, so the CW segment is full of 30–40 WPM exchanges (name and member number, often in cut numbers), with a runner and several callers on many frequencies. The live run and a replay each gave 92 spots of 91 calls. Issue #12 uses this recording to study the decoded text.

The recorder was killed rather than stopped, so the last frame was cut off (under 0.1 s). The file was then rewritten as a properly closed FLAC, sample for sample.

## 2026-12-09, 20:36 UTC: 20, 17, 15, 12 and 10 m at once

Five receivers at once, recorded with `--seconds 600`. The N2ADR filter board's 12/10 m low-pass (30 MHz) was in use for all five bands. Ordinary traffic; the CWT had ended.

| Band | File | Length | Bytes |
|---|---|---|---|
| 20 m | [`hl2_20m_14074000Hz_192k_20261209_203634Z.flac`](https://drive.google.com/file/d/1Bs3HOn_hvsbKhzxxot-JWEafhkGv88zg/view) | 600.1 s | 318,937,192 |
| 17 m | [`hl2_17m_18100000Hz_192k_20261209_203634Z.flac`](https://drive.google.com/file/d/1D3-Ec6LC-Eeozqxae8f7CK5zP5FiPAcr/view) | 600.1 s | 318,484,496 |
| 15 m | [`hl2_15m_21074000Hz_192k_20261209_203634Z.flac`](https://drive.google.com/file/d/1vqasnsMPubzxoI2iNMp30WbAkWoXaWnE/view) | 600.1 s | 330,654,958 |
| 12 m | [`hl2_12m_24915000Hz_192k_20261209_203634Z.flac`](https://drive.google.com/file/d/1U7j-6e8ZYwbCYPTcb0h19Y4to8SPPBzJ/view) | 600.1 s | 339,072,569 |
| 10 m | [`hl2_10m_28074000Hz_192k_20261209_203634Z.flac`](https://drive.google.com/file/d/1GCczhPfShkGtpl66asL2aqP2W-NAeaPm/view) | 600.1 s | 331,283,601 |

The live skimmer gave only 12 spots across the five bands (it spots CQs only by default), and it fell behind on 20 m, dropping 72 blocks there; the recordings are complete. A few packets arrived late or twice, and the recorder wrote them where they arrived, so a few milliseconds of IQ in each file may be out of order. Those same packets made the run report a nonsensical lost-packet count of about 3 × 2³².

## Results and logs

[`cwskim_results_20261207-09.zip`](https://drive.google.com/file/d/18h3M83zf08WjZ5nJzY1n-RLb7k0u_dNL/view) (20.6 MB) holds the scratch output from working on the skimmer with these and the 7 December recordings. Its `README.txt` explains each part:

- RBN scores of the four 7 December recordings at successive commits, and a station-by-station analysis of what RBN heard and why the skimmer missed it.
- Element-level dumps of W1AW's channel on 15 m, and the decoded text and waterfalls of each replay.
- Logs of the live `hl2` sessions, and the full decoded text of the CWT recording above (`rerun20_text.txt`, for issue #12).
