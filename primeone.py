"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              PRIME HARMONIC ENCODER v2.0 — The Persistence Engine            ║
║  Encode messages into prime-frequency wave superpositions with ECC repair    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
# !pip install reedsolo matplotlib numpy

import numpy as np
import matplotlib.pyplot as plt
from reedsolo import RSCodec
from dataclasses import dataclass
from typing import List, Tuple
import time

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EncoderConfig:
    """Configuration for the Prime Harmonic Encoder"""
    ecc_symbols: int = 16          # Reed-Solomon symbols (can fix ecc_symbols//2 errors)
    t_max: float = 800             # Time domain extent (higher = better freq resolution)
    num_samples: int = 2_000_000   # Number of time samples
    fft_power: int = 23            # FFT size as power of 2 (2^23 = 8M points)
    noise_level: float = 0.0       # Additive noise (0 = none)
    visualize: bool = True         # Show visualization

# ═══════════════════════════════════════════════════════════════════════════════
# PRIME GENERATION — Sieve of Eratosthenes
# ═══════════════════════════════════════════════════════════════════════════════

def sieve_of_eratosthenes(limit: int) -> List[int]:
    """Generate all primes up to limit using the Sieve of Eratosthenes"""
    if limit < 2:
        return []
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[0:2] = False
    for i in range(2, int(limit**0.5) + 1):
        if is_prime[i]:
            is_prime[i*i::i] = False
    return list(np.where(is_prime)[0])

def get_n_primes(n: int) -> List[int]:
    """Get the first n prime numbers"""
    # Estimate upper bound using prime number theorem
    if n < 6:
        limit = 15
    else:
        limit = int(n * (np.log(n) + np.log(np.log(n)) + 2))
    primes = sieve_of_eratosthenes(limit)
    while len(primes) < n:
        limit *= 2
        primes = sieve_of_eratosthenes(limit)
    return primes[:n]

# ═══════════════════════════════════════════════════════════════════════════════
# PRIME HARMONIC ENCODER
# ═══════════════════════════════════════════════════════════════════════════════

class PrimeHarmonicEncoder:
    def __init__(self, config: EncoderConfig = EncoderConfig()):
        self.config = config
        self.rs = RSCodec(config.ecc_symbols)
        
    def encode(self, message: str) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
        """Encode a message into a prime-frequency superposition wave"""
        print(f"📡 Encoding: \"{message[:50]}{'...' if len(message) > 50 else ''}\"")
        
        # Add Reed-Solomon error correction
        ecc_message = self.rs.encode(message.encode())
        data_payload = list(ecc_message)
        print(f"   └─ Payload: {len(message)} chars + {self.config.ecc_symbols} ECC = {len(data_payload)} bytes")
        
        # Get prime carrier frequencies
        carrier_primes = get_n_primes(len(data_payload))
        
        # Create time domain signal
        t = np.linspace(0, self.config.t_max, self.config.num_samples)
        
        print(f"   └─ Signal: {self.config.num_samples:,} samples, t_max={self.config.t_max}")
        print(f"   └─ Primes: {carrier_primes[0]} to {carrier_primes[-1]} ({len(carrier_primes)} frequencies)")
        
        # Build superposition: each character's ASCII value is the amplitude
        field = np.zeros(self.config.num_samples, dtype=np.float64)
        for ascii_val, prime in zip(data_payload, carrier_primes):
            field += ascii_val * np.cos(prime * t)
        
        return t, field, carrier_primes, data_payload
    
    def decode(self, t: np.ndarray, field: np.ndarray, 
               carrier_primes: List[int]) -> Tuple[str, List[int], dict]:
        """Decode a prime-frequency superposition back to message"""
        print(f"\n🔬 Decoding signal...")
        
        dt = t[1] - t[0]
        n_samples = len(field)
        
        # Apply Blackman window to reduce spectral leakage
        window = np.blackman(n_samples)
        windowed = field * window
        window_sum = np.sum(window)
        
        # FFT with zero-padding for better frequency resolution
        n_fft = 2 ** self.config.fft_power
        print(f"   └─ FFT size: {n_fft:,} points")
        
        fft_vals = np.fft.rfft(windowed, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        magnitudes = np.abs(fft_vals)
        
        # Extract amplitude at each prime frequency
        recovered_ascii = []
        for p in carrier_primes:
            # Find the frequency bin closest to p/(2π)
            target_freq = p / (2 * np.pi)
            idx = np.argmin(np.abs(freqs - target_freq))
            
            # Scale by window correction factor
            magnitude = magnitudes[idx] * (2.0 / window_sum)
            recovered_ascii.append(int(round(magnitude)))
        
        # Count raw errors before ECC
        stats = {'raw_errors': 0, 'correctable': True}
        
        # Attempt Reed-Solomon repair
        try:
            repaired_bytes, _, errata_pos = self.rs.decode(bytes(recovered_ascii))
            final_text = repaired_bytes.decode('utf-8')
            stats['raw_errors'] = len(errata_pos) if errata_pos else 0
            status = "✅ PERFECT RECOVERY" if stats['raw_errors'] == 0 else f"🔧 REPAIRED ({stats['raw_errors']} errors)"
        except Exception as e:
            final_text = "".join([chr(a) if 32 <= a <= 126 else "?" for a in recovered_ascii[:len(recovered_ascii)-self.config.ecc_symbols]])
            status = f"❌ UNRECOVERABLE"
            stats['correctable'] = False
        
        print(f"   └─ Status: {status}")
        
        return final_text, recovered_ascii, stats, (freqs, magnitudes, carrier_primes)

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def visualize_encoding(t, field, freqs, magnitudes, carrier_primes, 
                       original_payload, recovered_ascii, message, stats):
    """Create visualization of the encoding/decoding process"""
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('#0d1117')
    plt.rcParams.update({'text.color': 'white', 'axes.labelcolor': 'white', 
                         'xtick.color': 'white', 'ytick.color': 'white'})
    
    fig.suptitle('PRIME HARMONIC ENCODER v2.0 - The Persistence Engine', 
                 fontsize=16, fontweight='bold', color='#58a6ff')
    
    # 1. Time domain signal (zoomed)
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.set_facecolor('#161b22')
    zoom = min(3000, len(t))
    ax1.plot(t[:zoom], field[:zoom], color='#58a6ff', linewidth=0.5, alpha=0.9)
    ax1.set_xlabel('Time', color='#8b949e')
    ax1.set_ylabel('Amplitude', color='#8b949e')
    ax1.set_title('Superposition Wave (zoomed)', color='#c9d1d9')
    ax1.grid(True, alpha=0.2, color='#30363d')
    
    # 2. Frequency spectrum showing peaks
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_facecolor('#161b22')
    max_freq = carrier_primes[-1] / (2 * np.pi) * 1.1
    mask = freqs < max_freq
    ax2.semilogy(freqs[mask], magnitudes[mask] + 1, color='#7ee787', linewidth=0.5)
    ax2.set_xlabel('Frequency', color='#8b949e')
    ax2.set_ylabel('Magnitude (log)', color='#8b949e')
    ax2.set_title('Frequency Spectrum - Each Peak = One Character', color='#c9d1d9')
    ax2.grid(True, alpha=0.2, color='#30363d')
    
    # 3. Recovery accuracy
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.set_facecolor('#161b22')
    ax3.scatter(original_payload, recovered_ascii, alpha=0.6, s=30, color='#f778ba')
    ax3.plot([0, 255], [0, 255], '--', color='#7ee787', label='Perfect', linewidth=2)
    ax3.set_xlabel('Original ASCII', color='#8b949e')
    ax3.set_ylabel('Recovered ASCII', color='#8b949e')
    ax3.set_title('Recovery Accuracy', color='#c9d1d9')
    ax3.legend(facecolor='#161b22', labelcolor='white')
    ax3.grid(True, alpha=0.2, color='#30363d')
    ax3.set_xlim(0, 255)
    ax3.set_ylim(0, 255)
    
    # 4. Error distribution
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_facecolor('#161b22')
    errors = np.array(recovered_ascii) - np.array(original_payload)
    colors = ['#7ee787' if e == 0 else '#f85149' for e in errors]
    ax4.bar(range(len(errors)), errors, color=colors, alpha=0.8)
    ax4.axhline(0, color='#8b949e', linewidth=1)
    ax4.set_xlabel('Byte Position', color='#8b949e')
    ax4.set_ylabel('Error', color='#8b949e')
    n_errors = np.sum(errors != 0)
    ax4.set_title(f'Error Distribution - {n_errors} raw errors', color='#c9d1d9')
    ax4.grid(True, alpha=0.2, color='#30363d')
    
    plt.tight_layout()
    plt.savefig('prime_harmonic_analysis.png', dpi=150, facecolor='#0d1117', edgecolor='none')
    plt.show()
    print(f"\n[Saved] prime_harmonic_analysis.png")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  PRIME HARMONIC ENCODER v2.0 - The Persistence Engine")
    print("=" * 70)
    
    # Configuration
    config = EncoderConfig(
        ecc_symbols=20,         # Can fix up to 10 errors
        t_max=1200,             # Time extent (higher = better resolution)
        num_samples=3_000_000,  # 3M samples
        fft_power=24,           # 2^24 = 16M point FFT
        noise_level=0.3,        # Add some noise
        visualize=True
    )
    
    # The message that persists
    message = "THE CODE OF REALITY IS PERSISTENT. THROUGH NOISE AND CHAOS, TRUTH ENDURES. PRIMES ARE ETERNAL."
    
    # Encode
    encoder = PrimeHarmonicEncoder(config)
    start = time.time()
    t, field, carrier_primes, original_payload = encoder.encode(message)
    print(f"   └─ Encoding time: {time.time() - start:.2f}s")
    
    # Add noise
    if config.noise_level > 0:
        noise = np.random.normal(0, config.noise_level * np.std(field), len(field))
        field_noisy = field + noise
        snr = 10 * np.log10(np.var(field) / np.var(noise))
        print(f"\n🌊 Adding noise: SNR = {snr:.1f} dB")
    else:
        field_noisy = field
    
    # Decode
    start = time.time()
    final_text, recovered_ascii, stats, fft_data = encoder.decode(t, field_noisy, carrier_primes)
    print(f"   └─ Decoding time: {time.time() - start:.2f}s")
    
    # Results
    print("\n" + "=" * 70)
    print("  RECOVERED MESSAGE")
    print("=" * 70)
    print(f"  {final_text}")
    print("=" * 70)
    
    # Show error analysis
    errors = np.array(recovered_ascii) - np.array(original_payload)
    print(f"\n📊 Analysis:")
    print(f"   • Raw FFT errors: {np.sum(errors != 0)}")
    print(f"   • Max error magnitude: {np.max(np.abs(errors))}")
    print(f"   • ECC correctable: {stats['correctable']}")
    
    # Visualize
    if config.visualize:
        freqs, magnitudes, _ = fft_data
        visualize_encoding(t, field_noisy, freqs, magnitudes, carrier_primes, 
                          original_payload, recovered_ascii, message, stats)