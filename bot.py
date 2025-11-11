import os
import json
import glob
import math
import numpy as np
import librosa
import soundfile as sf
import pyloudnorm as pyln
from tqdm import tqdm

# ===============================
# CONFIG
# ===============================
DATASET_FOLDER = r"D:\MixBot\Mixer Dataset"  # Put your reference tracks here
REF_FEATURES_PATH = "reference_features.json"

# ===============================
# Utilities
# ===============================

def load_audio(path, sr=None, mono=False):
    y, sr = librosa.load(path, sr=sr, mono=mono)
    return y, sr

def compute_band_energy(y, sr, low, high, n_fft=4096):
    S = np.abs(librosa.stft(y, n_fft=n_fft))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    idx = np.where((freqs >= low) & (freqs < high))[0]
    if idx.size == 0:
        return 0.0
    return float(np.mean(S[idx, :]))

def stereo_width(left, right):
    mid = (left + right) / 2.0
    side = (left - right) / 2.0
    mid_e = np.sqrt(np.mean(mid**2)) + 1e-9
    side_e = np.sqrt(np.mean(side**2)) + 1e-9
    return float(side_e / mid_e)

def crest_factor(y):
    peak = np.max(np.abs(y)) + 1e-9
    rms = np.sqrt(np.mean(y**2)) + 1e-9
    return float(peak / rms)

def extract_features_file(path):
    info = {}
    try:
        data, sr = sf.read(path, always_2d=True)
        if data.shape[1] == 1:
            mono = True
            y = data[:,0]
        else:
            mono = False
            left = data[:,0]
            right = data[:,1]
            y = (left + right) / 2.0
    except Exception:
        y, sr = librosa.load(path, sr=None, mono=True)
        mono = True

    meter = pyln.Meter(sr)
    try:
        loudness = meter.integrated_loudness(y)
    except Exception:
        rms = np.sqrt(np.mean(y**2)) + 1e-9
        loudness = 20 * math.log10(rms)

    info['path'] = path
    info['sr'] = sr
    info['duration_s'] = float(len(y) / sr)
    info['rms'] = float(np.mean(librosa.feature.rms(y=y)))
    info['loudness_lufs'] = float(loudness)
    info['spectral_centroid'] = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    info['spectral_rolloff'] = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    info['spectral_flatness'] = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    info['crest_factor'] = crest_factor(y)
    info['band_sub'] = compute_band_energy(y, sr, 20, 80)
    info['band_low'] = compute_band_energy(y, sr, 80, 250)
    info['band_lowmid'] = compute_band_energy(y, sr, 250, 800)
    info['band_highmid'] = compute_band_energy(y, sr, 800, 4000)
    info['band_air'] = compute_band_energy(y, sr, 4000, 16000)

    try:
        if not mono:
            info['stereo_width'] = stereo_width(left, right)
        else:
            info['stereo_width'] = 0.0
    except:
        info['stereo_width'] = 0.0

    return info

# ===============================
# Build reference profile
# ===============================

def build_reference_features():
    wav_patterns = []
    for ext in ("*.wav","*.WAV","*.mp3","*.MP3","*.flac","*.FLAC","*.aiff","*.AIF","*.m4a"):
        wav_patterns += glob.glob(os.path.join(DATASET_FOLDER, "**", ext), recursive=True)

    print(f"Found {len(wav_patterns)} audio files in dataset.")
    if len(wav_patterns) == 0:
        raise SystemExit("No audio files found in dataset folder.")

    reference_features = []
    for p in tqdm(wav_patterns, desc="Extracting features"):
        try:
            f = extract_features_file(p)
            reference_features.append(f)
        except Exception as e:
            print("Failed for", p, ":", str(e))

    with open(REF_FEATURES_PATH, "w") as fh:
        json.dump(reference_features, fh, indent=2)
    print("Saved reference features to", REF_FEATURES_PATH)

def load_reference_stats():
    with open(REF_FEATURES_PATH, "r") as fh:
        ref = json.load(fh)

    def stat_mean(key):
        vals = [r[key] for r in ref if key in r and r[key] is not None]
        return float(np.mean(vals)) if len(vals)>0 else None

    stats = {
        'mean_rms': stat_mean('rms'),
        'mean_loudness_lufs': stat_mean('loudness_lufs'),
        'mean_spectral_centroid': stat_mean('spectral_centroid'),
        'mean_spectral_rolloff': stat_mean('spectral_rolloff'),
        'mean_lowmid_ratio': np.mean([ (r['band_lowmid'] / (r['band_highmid']+1e-9)) for r in ref ]),
        'mean_stereo_width': stat_mean('stereo_width'),
        'num_refs': len(ref)
    }
    return ref, stats

# ===============================
# Analysis functions
# ===============================

def compare_to_reference(user_path, ref_stats, ref_list):
    user = extract_features_file(user_path)
    detailed_suggestions = {"EQ": [], "Compression": [], "Stereo": [], "Master": []}

    # -------------------- EQ Suggestions (dynamic from reference) --------------------
    # Compare band energies to reference mean values
    bands = ['band_sub','band_low','band_lowmid','band_highmid','band_air']
    for band in bands:
        user_val = user.get(band, 0)
        ref_vals = [r[band] for r in ref_list if band in r]
        ref_mean = np.mean(ref_vals)
        if user_val > ref_mean * 1.1:
            gain_db = -20 * (user_val / (ref_mean+1e-9) - 1)
            detailed_suggestions["EQ"].append({
                "band": band,
                "gain_db": round(gain_db,1),
                "reason": f"Your {band} energy ({user_val:.2f}) is higher than reference mean ({ref_mean:.2f}); consider reducing to match reference tone."
            })
        elif user_val < ref_mean * 0.9:
            gain_db = 20 * (1 - user_val / (ref_mean+1e-9))
            detailed_suggestions["EQ"].append({
                "band": band,
                "gain_db": round(gain_db,1),
                "reason": f"Your {band} energy ({user_val:.2f}) is lower than reference mean ({ref_mean:.2f}); consider boosting to match reference tone."
            })

    # -------------------- Compression Suggestions (based on crest factor) --------------------
    user_cf = user['crest_factor']
    ref_cf = np.mean([r['crest_factor'] for r in ref_list])
    if user_cf < ref_cf * 0.9:
        ratio = round(min(3.0, 6.0 - user_cf), 1)
        detailed_suggestions["Compression"].append({
            "track": "Overall",
            "ratio": f"{ratio}:1",
            "attack_ms": 20,
            "release_ms": 200,
            "reason": f"Your track crest factor ({user_cf:.2f}) is lower than reference ({ref_cf:.2f}); track may be over-compressed. Reduce compression to match reference dynamics."
        })
    elif user_cf > ref_cf * 1.1:
        ratio = round(max(1.5, 6.0 - user_cf),1)
        detailed_suggestions["Compression"].append({
            "track": "Overall",
            "ratio": f"{ratio}:1",
            "attack_ms": 20,
            "release_ms": 200,
            "reason": f"Your track crest factor ({user_cf:.2f}) is higher than reference ({ref_cf:.2f}); track may be too dynamic. Compress slightly to match reference."
        })

    # -------------------- Stereo Suggestions --------------------
    user_sw = user['stereo_width']
    ref_sw = np.mean([r['stereo_width'] for r in ref_list])
    if user_sw < ref_sw * 0.9:
        widen_percent = round((ref_sw - user_sw) * 100, 1)
        detailed_suggestions["Stereo"].append({
            "track": "Overall",
            "advice": f"Widen ~{widen_percent}%",
            "reason": f"Your stereo width ({user_sw:.2f}) is narrower than reference mean ({ref_sw:.2f}); consider widening instruments/FX."
        })
    elif user_sw > ref_sw * 1.1:
        detailed_suggestions["Stereo"].append({
            "track": "Overall",
            "advice": f"Reduce width slightly",
            "reason": f"Your stereo width ({user_sw:.2f}) is wider than reference mean ({ref_sw:.2f}); consider narrowing some elements."
        })

    # -------------------- Master / Loudness Suggestions --------------------
    user_lufs = user.get('loudness_lufs')
    ref_lufs = np.mean([r['loudness_lufs'] for r in ref_list])
    if user_lufs < ref_lufs - 1.5:
        detailed_suggestions["Master"].append({
            "advice": "Increase loudness using limiter",
            "target_lufs": round(ref_lufs,1),
            "reason": f"Your track ({user_lufs:.1f} LUFS) is quieter than reference ({ref_lufs:.1f} LUFS); raise loudness to match reference."
        })
    elif user_lufs > ref_lufs + 1.5:
        detailed_suggestions["Master"].append({
            "advice": "Reduce limiter ceiling or bus compression",
            "target_lufs": round(ref_lufs,1),
            "reason": f"Your track ({user_lufs:.1f} LUFS) is louder than reference ({ref_lufs:.1f} LUFS); reduce to match reference."
        })
    else:
        detailed_suggestions["Master"].append({
            "advice": "LUFS within reference range",
            "target_lufs": round(ref_lufs,1),
            "reason": f"LUFS is close to reference ({user_lufs:.1f} vs {ref_lufs:.1f})"
        })

    # -------------------- Save per track --------------------
    result = {"file": user_path, "detailed_suggestions": detailed_suggestions}
    out_json = os.path.join("track_suggestions", os.path.basename(user_path) + ".json")
    os.makedirs("track_suggestions", exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(result, fh, indent=2)

    return result
def analyze_tracks(input_path, ref_stats, ref_list):
    if os.path.isdir(input_path):
        audio_files = []
        for ext in ("*.wav","*.WAV","*.mp3","*.MP3","*.flac","*.FLAC","*.aiff","*.AIF","*.m4a"):
            audio_files += glob.glob(os.path.join(input_path, "**", ext), recursive=True)
    elif os.path.isfile(input_path):
        audio_files = [input_path]
    else:
        raise SystemExit("Invalid path: " + input_path)

    results = []
    for f in tqdm(audio_files, desc="Analyzing tracks"):
        try:
            res = compare_to_reference(f, ref_stats, ref_list)
            results.append(res)
        except Exception as e:
            print("Failed to process", f, ":", e)

    with open("batch_action_plan.json", "w") as fh:
        json.dump(results, fh, indent=2)

    return results

# ===============================
# Main
# ===============================
if __name__ == "__main__":
    if not os.path.exists(REF_FEATURES_PATH):
        print("Reference profile not found. Building from dataset...")
        build_reference_features()

    ref, stats = load_reference_stats()
    print(f"Loaded reference profile ({stats['num_refs']} tracks).")

    user_input = input("Enter path to your track or folder of tracks: ").strip()
    results = analyze_tracks(user_input, stats, ref)



    # Print results cleanly
    for res in results:
        print(f"\n=== Suggestions for {res['file']} ===")
        for category, items in res['detailed_suggestions'].items():
            if not items:
                continue
            print(f"\n[{category}]")
            for item in items:
                if category == "EQ":
                    print(f"-> {item['band']} | Freq: {item.get('freq','N/A')} Hz | Gain: {item.get('gain_db','N/A')} dB | Q: {item.get('Q','N/A')} | Reason: {item.get('reason','')}")
                elif category == "Compression":
                    print(f"-> {item.get('track','N/A')} | Ratio: {item.get('ratio','N/A')} | Attack: {item.get('attack_ms','N/A')} ms | Release: {item.get('release_ms','N/A')} ms | Reason: {item.get('reason','')}")
                elif category == "Stereo":
                    print(f"-> {item.get('track','N/A')} | {item.get('advice','')} | Reason: {item.get('reason','')}")
                elif category == "Master":
                    print(f"-> Advice: {item.get('advice','')} | Target LUFS: {item.get('target_lufs','N/A')} | Reason: {item.get('reason','')}")
