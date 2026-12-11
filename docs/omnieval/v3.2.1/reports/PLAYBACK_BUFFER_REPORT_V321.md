# V3.2.1 Playback Buffer Note

No new playback experiment was run in EXP-DUPLEX-02. The V3.2 playback results
remain frozen and are **SIMULATED**:

- WSL2 `/dev/snd` exposes only `timer`; no PCM device.
- No `aplay` / `pactl`.
- TTAP, real PlaybackGap, real underrun, and actual speaker-stop latency are
  **UNAVAILABLE**.
- V3.2 simulated buffers 0/100/200/400/800 ms: P95 first-play 0/0/875.7/989.5/1008 ms;
  P50 underrun 663→657 ms. Those numbers must not be presented as device measurements.

See the frozen V3.2 `PLAYBACK_BUFFER_REPORT.md` for the simulation method and
the complete caveat. V3.2.1 only adds server-side cancellation and new-audio
arrival timings; it does not claim playback.

The next required step is a real PCM/loopback device with timestamped
playback start/stop, then re-run the interruption chain end-to-end.
