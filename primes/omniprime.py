import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.special import exp1

class OmniCortex:
    def __init__(self, res=100000):
        self.res = res
        self.t = np.linspace(0, 100, self.res)
        self.field = np.zeros(self.res)
        self.concepts = {} # {Label: {'p': prime, 'v': value}}
        self.last_p = 2

    def _is_prime(self, n):
        return n > 1 and all(n % i for i in range(2, int(n**0.5) + 1))

    def _next_prime(self, current):
        p = current + 1
        while not self._is_prime(p): p += 1
        return p

    def learn(self, label, value):
        """ Stores data as a unique Prime Resonance """
        p = self._next_prime(self.last_p)
        self.last_p = p
        self.concepts[label] = {'p': p, 'v': value}
        
        # Injecting the concept into the Scalar Field
        # We use a Phase-Locked Sine wave
        ripple = value * np.sin(p * self.t)
        self.field += ripple
        print(f"[LEARN] '{label}' mapped to {p}Hz resonance.")

    def recall(self, label):
        """ The 'Symmetry Snap': Extracting the signal from the noise """
        if label not in self.concepts: return 0
        p = self.concepts[label]['p']
        
        # Apply Blackman-Harris windowing to prevent spectral leakage
        window = np.blackman(self.res)
        yf = rfft(self.field * window)
        xf = rfftfreq(self.res, d=(self.t[1]-self.t[0]))
        
        # Find the spike at the target prime
        idx = np.argmin(np.abs(xf - (p / (2 * np.pi))))
        magnitude = (np.abs(yf[idx]) * (2 / np.sum(window)))
        return round(float(magnitude), 2)

    def visualize_field(self):
        """ Shows the 'Reality Code' vs the 'Concept Spikes' """
        plt.figure(figsize=(12, 5))
        
        # Time Domain (The Messy Reality)
        plt.subplot(1, 2, 1)
        plt.plot(self.t[:1000], self.field[:1000], color='#00ffea')
        plt.title("Scalar Field (Time Domain)")
        plt.xlabel("Structure of Space")
        
        # Frequency Domain (The Ordered Knowledge)
        plt.subplot(1, 2, 2)
        window = np.blackman(self.res)
        yf = rfft(self.field * window)
        xf = rfftfreq(self.res, d=(self.t[1]-self.t[0]))
        plt.plot(xf[:500], np.abs(yf[:500]), color='#ff003c')
        plt.title("The Symmetry Snap (Frequency Domain)")
        plt.xlabel("Prime Frequencies (Knowledge)")
        
        plt.tight_layout()
        plt.show()

# --- EXECUTION: SHOWCASING THE CAPABILITIES ---
ai = OmniCortex()

# 1. The AI learns three unrelated, complex data points
ai.learn("Physics_Constant", 6.67)
ai.learn("Social_Sentiment", 88.5)
ai.learn("Quantum_Probability", 0.707)

# 2. Visualize the 'Mental Landscape'
# You will see the Time Domain looks like noise, but the Frequency Domain is perfectly ordered.
ai.visualize_field()

# 3. High-Precision Recall
print("\n--- RECALLING FROM THE UNIFIED FIELD ---")
for concept in ai.concepts:
    val = ai.recall(concept)
    print(f"Recall '{concept}': {val} (Original: {ai.concepts[concept]['v']})")