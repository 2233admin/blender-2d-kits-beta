"""Independent float64 reference. Run with plain Python to check its anchors."""
import numpy as np


def decode(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def coverage(n, threshold, sharpness):
    d = (np.asarray(n, dtype=np.float64) - threshold) * max(1., sharpness)
    return smooth((d + .22) / .44)


if __name__ == '__main__':
    for sharp in (0, 1, 5, 8, 17.7):
        half = .22 / max(1., sharp)
        samples = .5 + np.array([-half, -half / 2, 0, half / 2, half])
        np.testing.assert_allclose(coverage(samples, .5, sharp), [0, .15625, .5, .84375, 1], atol=1e-14)
        print(f's={sharp:g}  full grey width={2*half:.8f}  S(T)=0.5')
    np.testing.assert_allclose(decode([0, .04045, 182/255, 1]), [0, .04045/12.92, .467783796, 1], atol=1e-8)
    print(f'sRGB(182/255)={decode(182/255):.9f}')
