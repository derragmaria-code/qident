"""Run with python examples/quickstart.py after installing qident."""
import numpy as np
import qident as qi


def main():
    x, y = np.indices((2, 2))
    aligned = np.stack([x, y], axis=-1)
    collision = np.stack([x+y, 0*x], axis=-1)
    shifted = np.stack([aligned+[1, 0], aligned-[1, 0]])
    print(f"{'representation':<19} epsilon   B_star   C_star   G_star")
    for name, z, objects in [('aligned', aligned, False), ('collision', collision, False),
                             ('object shift', shifted, True)]:
        r = qi.grid(z, objects=objects)
        print(f"{name:<19} {r.epsilon:7.3f}  {r.B_star:7.3f}  {r.C_star:7.3f}  {r.G_star:7.3f}")
        assert r.bound_ok


if __name__ == "__main__":
    main()
