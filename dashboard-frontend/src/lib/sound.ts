/**
 * Critical-alert chime, synthesised with Web Audio (no audio files).
 * Browsers only allow sound after a user gesture — signing in counts.
 */
let ctx: AudioContext | null = null;

function audio(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const AC = window.AudioContext || (window as any).webkitAudioContext;
  if (!AC) return null;
  ctx = ctx ?? new AC();
  if (ctx.state === "suspended") void ctx.resume();
  return ctx;
}

export function playCriticalChime(volume = 0.25): boolean {
  const ac = audio();
  if (!ac) return false;
  const start = ac.currentTime + 0.02;
  [0, 0.22, 0.44].forEach((offset, i) => {
    const osc = ac.createOscillator();
    const gain = ac.createGain();
    osc.type = "triangle";
    osc.frequency.value = i === 2 ? 1046.5 : 880;
    gain.gain.setValueAtTime(0, start + offset);
    gain.gain.linearRampToValueAtTime(volume, start + offset + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + offset + 0.18);
    osc.connect(gain).connect(ac.destination);
    osc.start(start + offset);
    osc.stop(start + offset + 0.2);
  });
  return true;
}
