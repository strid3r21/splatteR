import React, { useEffect, useRef, useState } from "react";
import { Camera, Circle, Loader2, Square, X } from "lucide-react";

/**
 * Record a walk-around video with the phone's (rear) camera, for the orbit-video
 * pipeline. Needs HTTPS (or localhost) for live camera access; elsewhere the caller
 * falls back to the phone's own camera app via <input capture>.
 */

export const SCAN_MAX_S = 30;

export const cameraScanSupported = () =>
  typeof window !== "undefined" &&
  window.isSecureContext &&
  Boolean(navigator.mediaDevices?.getUserMedia) &&
  typeof window.MediaRecorder !== "undefined";

function pickMime(): string {
  const options = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
  return options.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
}

interface Props {
  onClose: () => void;
  /** subject: an object/person to cut out; place: keep the whole surroundings */
  onCaptured: (file: File, seconds: number, target: "subject" | "place") => void;
}

export const CameraScan: React.FC<Props> = ({ onClose, onCaptured }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const startRef = useRef(0);
  const [ready, setReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<string>("");
  const [target, setTarget] = useState<"subject" | "place">("subject");
  const targetRef = useRef(target);
  targetRef.current = target;

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 1920 },
            height: { ideal: 1080 },
            frameRate: { ideal: 30 },
          },
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        const s = stream.getVideoTracks()[0]?.getSettings();
        if (s?.width && s?.height) setRes(`${s.width}×${s.height}`);
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        setReady(true);
      } catch (err: any) {
        setError(
          err?.name === "NotAllowedError"
            ? "Camera permission was refused. Allow camera access for this site and try again."
            : `Could not open the camera: ${err?.message || err}`
        );
      }
    })();
    return () => {
      cancelled = true;
      try {
        if (recRef.current && recRef.current.state !== "inactive") recRef.current.stop();
      } catch {
        // ignore
      }
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  // timer + auto stop at the orbit-video limit
  useEffect(() => {
    if (!recording) return;
    const id = window.setInterval(() => {
      const s = (performance.now() - startRef.current) / 1000;
      setElapsed(s);
      if (s >= SCAN_MAX_S) stop();
    }, 200);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recording]);

  const start = () => {
    const stream = streamRef.current;
    if (!stream) return;
    const mimeType = pickMime();
    let rec: MediaRecorder;
    try {
      rec = new MediaRecorder(stream, { ...(mimeType ? { mimeType } : {}), videoBitsPerSecond: 16_000_000 });
    } catch {
      rec = new MediaRecorder(stream);
    }
    chunksRef.current = [];
    rec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
    };
    rec.onstop = () => {
      const seconds = (performance.now() - startRef.current) / 1000;
      const type = rec.mimeType || mimeType || "video/webm";
      const ext = type.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(chunksRef.current, { type: type.split(";")[0] });
      const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");
      if (blob.size === 0 || seconds < 2) {
        setError("That recording was too short. Record at least 5 seconds while walking around.");
        setRecording(false);
        return;
      }
      onCaptured(new File([blob], `scan-${stamp}.${ext}`, { type: blob.type }), seconds, targetRef.current);
    };
    rec.start(1000);
    recRef.current = rec;
    startRef.current = performance.now();
    setElapsed(0);
    setRecording(true);
  };

  const stop = () => {
    const rec = recRef.current;
    if (rec && rec.state !== "inactive") rec.stop();
  };

  const tooShort = recording && elapsed < 8;

  return (
    <div className="scan-shell">
      <video ref={videoRef} className="scan-video" muted playsInline />
      {!recording && ready && (
        <div className="scan-tips">
          <div className="segmented">
            <button type="button" className={target === "subject" ? "active" : ""} onClick={() => setTarget("subject")}>
              Object / person
            </button>
            <button type="button" className={target === "place" ? "active" : ""} onClick={() => setTarget("place")}>
              Room / place
            </button>
          </div>
          {target === "subject" ? (
            <span>Walk slowly all the way around it, keeping it in the middle of the frame. The background is cut away.</span>
          ) : (
            <span>Walk slowly sideways in an arc, facing the middle of the space. Don't just turn on the spot.</span>
          )}
          <span>Use good light, move smoothly, and aim for 15–30 s. It must stay still while you scan.</span>
        </div>
      )}
      {recording && (
        <div className="scan-guide" aria-hidden>
          <div className="scan-reticle" />
        </div>
      )}

      <div className="scan-top">
        <span className="scan-res">{res}</span>
        <button className="icon-btn" onClick={onClose} title="Close camera">
          <X size={18} />
        </button>
      </div>

      {error && <div className="scan-error">{error}</div>}

      <div className="scan-bottom">
        {recording && (
          <div className="scan-timer">
            <span className={tooShort ? "warn" : ""}>
              {elapsed.toFixed(0)}s / {SCAN_MAX_S}s{tooShort ? " · keep going" : ""}
            </span>
            <div className="scan-progress">
              <div style={{ width: `${Math.min(100, (elapsed / SCAN_MAX_S) * 100)}%` }} />
            </div>
          </div>
        )}
        {!ready && !error ? (
          <Loader2 size={28} className="spin" />
        ) : recording ? (
          <button className="scan-btn stop" onClick={stop} title="Stop and use this scan">
            <Square size={26} />
          </button>
        ) : (
          <button className="scan-btn" onClick={start} disabled={!ready} title="Start recording">
            <Circle size={30} />
          </button>
        )}
        <span className="scan-caption">
          <Camera size={13} /> {recording ? "Recording — walk around slowly" : "Tap to start the scan"}
        </span>
      </div>
    </div>
  );
};
