# Software Defined Radio (SDR) — AM/FM Demodulation with RTL-SDR

A small, self-contained Python project that receives AM and FM broadcast with an
RTL-SDR dongle (RTL2832U + R820T2 / R860) and demodulates IQ samples to audio.
Supports live playback and WAV output, and ships with a mock source so you can
exercise the full pipeline without any hardware.

## Hardware

- RTL-SDR USB dongle (RTL2832U + R820T2 / R860)
- `librtlsdr` installed on the host OS

## Install

```sh
pip install -r requirements.txt
```

macOS:

```sh
brew install librtlsdr
```

Linux (Debian/Ubuntu):

```sh
sudo apt install librtlsdr0
```

## Quickstart

FM broadcast:

```sh
python cli.py --mode fm --freq 89.1M --duration 20
```

AM broadcast:

```sh
python cli.py --mode am --freq 594k --sample-rate 240000 --duration 20
```

No-hardware smoke test (writes a WAV using the built-in mock source):

```sh
python cli.py --mode fm --freq 100M --mock --output out.wav --duration 5
```

## Signal Flow

FM path:

```
 RTL-SDR ──► IQ @ 1 MSPS ──► freq shift +100 kHz ──► BPF ──► decimate
                                                                │
                                                                ▼
                                                         FM discriminator
                                                   angle(z[n] · conj(z[n-1]))
                                                                │
                                                                ▼
                                                de-emphasis (τ = 75 µs) ──► LPF 15 kHz
                                                                │
                                                                ▼
                                                         resample → 48 kHz → sink
```

AM path:

```
 RTL-SDR ──► IQ @ 240 kSPS ──► freq shift +100 kHz ──► BPF ──► decimate
                                                                 │
                                                                 ▼
                                                         envelope  |z[n]|
                                                                 │
                                                                 ▼
                                                      DC removal ──► LPF 5 kHz
                                                                 │
                                                                 ▼
                                                         resample → 48 kHz → sink
```

IF-offset tuning: the SDR is tuned 100 kHz below the target station so the DC
spike falls outside the audio band; the demodulator then shifts the baseband
back by +100 kHz. Override with `--offset`.

## CLI Options

| Flag            | Default             | Meaning                                                     |
|-----------------|---------------------|-------------------------------------------------------------|
| `--mode`        | (required)          | `am` or `fm`                                                |
| `--freq`        | (required)          | Station center frequency, e.g. `89.1M`, `594k`              |
| `--sample-rate` | 1 MSPS (FM), 240 kSPS (AM) | SDR sample rate in Hz                                |
| `--gain`        | `auto`              | `auto` or gain in dB                                        |
| `--duration`    | 10                  | Seconds to capture (signal time). `0` = run until Ctrl+C    |
| `--output`      | (live playback)     | Write a 16-bit mono WAV to this path instead of playing     |
| `--mock`        | off                 | Force the built-in mock source (no device required)         |
| `--audio-rate`  | 48000               | Output audio sample rate                                    |
| `--offset`      | 100000              | IF offset in Hz                                             |

## Troubleshooting

- `usb_claim_interface error -6`: another process holds the device. On Linux,
  unload the kernel driver with `sudo rmmod dvb_usb_rtl28xxu` and stop any
  running `rtl_tcp` / `rtl_fm`. On macOS, unplug and re-plug the dongle.
- Distortion or silence: try a fixed `--gain` (e.g. `30`) instead of `auto`.
  FM needs at least 1 MSPS so the ±75 kHz deviation fits inside the passband.
- `sounddevice` init errors: switch to file output with `--output foo.wav` to
  verify the DSP path without an audio device.

## Testing

```sh
pytest tests/
```

Covers tone recovery, block-streaming continuity across `process()` calls, and
FM de-emphasis attenuation.

## Project Layout

```
sdr/
  rtlsdr_source.py   # RTL-SDR wrapper with a mock fallback
  filters.py         # FIR lowpass, streaming Decimator, Deemphasis
  am_demod.py        # AMDemodulator: NCO → LPF → decim → envelope → DC-block
  fm_demod.py        # FMDemodulator: NCO → LPF → decim → discriminator → de-emphasis
  audio_sink.py      # AudioSink (sounddevice) and WavFileSink
cli.py               # argparse entry point
tests/               # pytest suite
```
