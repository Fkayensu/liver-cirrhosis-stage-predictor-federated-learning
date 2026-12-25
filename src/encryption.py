import numpy as np

class EncryptionSimulator:
    """
    A class to simulate encryption and decryption operations.

    This simulator adds and removes random noise to mimic the effect of
    encryption and decryption without implementing actual cryptographic algorithms.

    Attributes:
        key_length (int): The simulated key length for encryption.
        exact (bool): True makes decrypt() remove exactly the noise that encrypt() added. False keeps the
            behavior of the original code, where decrypt() subtracted new noise and left a random error
            (SD 0.014) on every value.
    """
    def __init__(self, key_length=2048, exact=True):
        """
        Initialize the EncryptionSimulator.

        Args:
            key_length (int, optional): The simulated key length. Defaults to 2048.
            exact (bool, optional): Whether decryption recovers the original values. Defaults to True.
        """
        self.key_length = key_length
        self.exact = exact
        self._key = np.random.randint(2**31) if exact else None

    def _noise(self, shape):
        """Encryption noise. With exact=True it is generated from the shared key, so both sides can recompute it."""
        source = np.random.default_rng(self._key) if self.exact else np.random
        return source.normal(0, 0.01, shape)

    def encrypt(self, data):
        """
        Simulate encryption by adding random noise to the data.

        Args:
            data (numpy.ndarray): The data to be "encrypted".

        Returns:
            numpy.ndarray: The "encrypted" data with added noise.
        """
        return data + self._noise(data.shape)

    def decrypt(self, encrypted_data):
        """
        Simulate decryption by removing the added noise from the data.

        Args:
            encrypted_data (numpy.ndarray): The "encrypted" data to be decrypted.

        Returns:
            numpy.ndarray: The "decrypted" data with noise removed.
        """
        # Simulate decryption by removing the added noise
        return encrypted_data - self._noise(encrypted_data.shape)

def encrypt_vector(encryption_simulator, vector):
    """
    Encrypt a vector using the provided encryption simulator.

    Args:
        encryption_simulator (EncryptionSimulator): The encryption simulator to use.
        vector (list or numpy.ndarray): The vector to be encrypted.

    Returns:
        numpy.ndarray: The encrypted values.
    """
    # Works on the whole array at once. The original code looped over the elements, which was much slower.
    vector = vector.detach().cpu().numpy() if hasattr(vector, 'detach') else np.asarray(vector, dtype=np.float64)
    return encryption_simulator.encrypt(vector)

def decrypt_vector(encryption_simulator, vector):
    """
    Decrypt a vector using the provided encryption simulator.

    Args:
        encryption_simulator (EncryptionSimulator): The encryption simulator to use.
        vector (list or numpy.ndarray): The vector to be decrypted.

    Returns:
        numpy.ndarray: The decrypted values.
    """
    return encryption_simulator.decrypt(np.asarray(vector, dtype=np.float64))
