"""CLI entry point for the RTL-SDR AM/FM demodulator."""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from typing import Optional

from sdr.rtlsdr_source import open_source
from sdr.am_demod import AMDemodulator
from sdr.fm_demod import FMDemodulator
from sdr.audio_sink import AudioSink, WavFileSink


log = logging.getLogger("sdr.cli")


_FREQ_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([kKmMgG]?)\s*$")


def parse_freq(value: str) -> float:
    """Parse '89.1M', '594k', '1.2G', or a bare Hz number into float Hz."""
    m = _FREQ_RE.match(value)
    if not m:
        raise argparse.ArgumentTypeError(f"invalid frequency: {value!r}")
    base = float(m.group(1))
    suffix = m.group(2).lower()
    mult = {"": 1.0, "k": 1e3, "m": 1e6, "g": 1e9}[suffix]
    return base * mult


def parse_gain(value: str):
    if value.strip().lower() == "auto":
        return "auto"
    try:
        return float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid gain: {value!r}") from e


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli.py",
        description="RTL-SDR based AM/FM demodulator",
    )
    p.add_argument("--mode", choices=["am", "fm"], required=True)
    p.add_argument("--freq", type=parse_freq, required=True,
                   help="Station center frequency, e.g. 89.1M or 594k")
    p.add_argument("--sample-rate", type=float, default=None,
                   help="SDR sample rate in Hz (default: 1e6 FM, 240e3 AM)")
    p.add_argument("--gain", type=parse_gain, default="auto",
                   help="'auto' or gain in dB")
    p.add_argument("--duration", type=float, default=10.0,
                   help="Seconds to capture; 0 = run until Ctrl+C")
    p.add_argument("--output", type=str, default=None,
                   help="WAV file path; if omitted, play live")
    p.add_argument("--mock", action="store_true",
                   help="Use mock source (no hardware required)")
    p.add_argument("--audio-rate", type=int, default=48000)
    p.add_argument("--offset", type=float, default=None,
                   help="Override IF offset in Hz (default: +100000)")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.sample_rate is None:
        sample_rate = 1_000_000.0 if args.mode == "fm" else 240_000.0
    else:
        sample_rate = float(args.sample_rate)

    # Tune 100 kHz below the station so the DC spike lands outside the audio band,
    # then have the demodulator shift back by +100 kHz. User can override.
    if_offset = 100_000.0 if args.offset is None else float(args.offset)
    tune_freq = args.freq - if_offset

    log.info("mode=%s station=%.3f MHz tune=%.3f MHz offset=%+.1f kHz sr=%.0f Hz",
             args.mode, args.freq / 1e6, tune_freq / 1e6, if_offset / 1e3, sample_rate)

    source = open_source(
        sample_rate_hz=sample_rate,
        center_freq_hz=tune_freq,
        gain=args.gain,
        use_mock=args.mock,
        mock_mode=args.mode,
    )

    if args.mode == "fm":
        demod = FMDemodulator(
            input_rate_hz=sample_rate,
            audio_rate_hz=args.audio_rate,
            freq_offset_hz=if_offset,
        )
    else:
        demod = AMDemodulator(
            input_rate_hz=sample_rate,
            audio_rate_hz=args.audio_rate,
            freq_offset_hz=if_offset,
        )

    if args.output:
        sink = WavFileSink(args.output, sample_rate_hz=args.audio_rate)
        log.info("writing WAV to %s", args.output)
    else:
        sink = AudioSink(sample_rate_hz=args.audio_rate)
        log.info("live playback via sounddevice")

    block_size = max(1, int(sample_rate * 0.1))
    infinite = args.duration <= 0.0
    start = time.monotonic()
    last_log = start
    blocks = 0
    # Track elapsed in signal time, not wall clock: MockSource returns instantly,
    # and with a real SDR the two should agree anyway since read() blocks on hardware.
    samples_read = 0

    try:
        while True:
            signal_elapsed = samples_read / sample_rate
            if not infinite and signal_elapsed >= args.duration:
                break

            iq = source.read(block_size)
            samples_read += iq.size
            audio = demod.process(iq)
            sink.write(audio)
            blocks += 1

            now = time.monotonic()
            if now - last_log >= 1.0:
                log.info("signal=%.1fs blocks=%d", signal_elapsed, blocks)
                last_log = now
    except KeyboardInterrupt:
        log.info("interrupted by user")
    finally:
        try:
            sink.close()
        finally:
            source.close()

    log.info("done: signal=%.1fs wall=%.1fs blocks=%d",
             samples_read / sample_rate, time.monotonic() - start, blocks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
