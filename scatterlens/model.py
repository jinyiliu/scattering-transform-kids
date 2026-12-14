import torch
import numpy as np
from typing import Callable

from scatterlens.emulator import Emulator

class Model:
    def __init__(
            self,
            emulator: Emulator,
            systematics: list[str] | None=None,
            IA_kwargs: dict | None=None,
            baryon_kwargs: dict | None=None,
            photoz_kwargs: dict | None=None,
            dv_indicies: list[int] | np.ndarray | None=None,
    ):
        """Forward model the statistics with systematic effects.

        Args:
            emulator:
            systematics:
            IA_kwargs:
            baryon_kwargs:
            photoz_kwargs:
            dv_indicies:
        """
        self.emulator = emulator
        if emulator.bias is not None:
            self.emu_bias = emulator.bias
        else:
            self.emu_bias = np.ones(emulator.n_features)

        self.dv_indicies = dv_indicies

        if systematics:
            if not any(syst in ("IA", "baryon", "photoz") for syst in systematics):
                raise ValueError
            if "photoz" in systematics and systematics[-1] != "photoz":
                raise ValueError

        self.systematics = systematics

        if IA_kwargs:
            self.IA_poly_coefs = self._load_poly_coefs(IA_kwargs)
            self.IA_kwargs = IA_kwargs
            self.IA_fid = self._get_IA_fid()

        if baryon_kwargs:
            self.baryon_poly_coefs = self._load_poly_coefs(baryon_kwargs)
            self.baryon_kwargs = baryon_kwargs
            self.baryon_fid = self._get_baryon_fid()

        if photoz_kwargs:
            self.photoz_poly_coefs = self._load_poly_coefs(photoz_kwargs)
            self.photoz_kwargs = photoz_kwargs
            self.photoz_fid = self._get_photoz_fid()
            self.zbin_combos = photoz_kwargs["zbin_combos"]
            self.ng_zbin = photoz_kwargs["ng_zbin"]
            self.photoz_shift_matrix = self._build_photoz_shift_matrix()


    def predict(self, params) -> np.ndarray:
        dv = self.emulator.predict(params[:4]) * self.emu_bias
        if self.systematics:
            for i, (syst, param) in enumerate(zip(self.systematics, params[4:])):
                match syst:
                    case "IA":
                        dv *= self.IA(param)
                    case "baryon":
                        dv *= self.baryon(param)
                    case "photoz":
                        dv *= self.photoz(params[4 + i:])
                        break
                    case _:
                        pass

        if self.dv_indicies is not None:
            return dv[..., self.dv_indicies]

        return dv



    def IA(self, A_IA) -> np.ndarray:
        """Intrinsic alignment model.

        Args:
            A_IA: Amplitude of the intrinsic alignment signal.
        """
        degree = self.IA_poly_coefs.shape[0] - 1
        X = np.vander(x=[A_IA], N=degree + 1, increasing=False)
        IA_scaling = (X @ self.IA_poly_coefs).squeeze(0) / self.IA_fid
        return IA_scaling

    def baryon(self, b_bary) -> np.ndarray:
        """Baryonic feedback model.

        Args:
            b_bary: Baryonic feedback parameter.
        """
        degree = self.baryon_poly_coefs.shape[0] - 1
        X = np.vander(x=[b_bary], N=degree + 1, increasing=False)
        baryon_scaling = (X @ self.baryon_poly_coefs).squeeze(0) / self.baryon_fid
        return baryon_scaling

    def photoz(self, dz_shifts: np.ndarray) -> np.ndarray:
        """Photo-z shift model.

        Args:
            dz_shifts: Photo-z shift for each tomographic bin (length
                ``n_zbins``, actual delta-z, indexed as ``dz_shifts[zbin - 1]``).
        """
        dz_shifts = np.asarray(dz_shifts, dtype=float)
        degree = self.photoz_poly_coefs.shape[0] - 1

        shifts = self.photoz_shift_matrix @ dz_shifts
        X = np.vander(shifts, N=degree + 1, increasing=False)
        photoz_scaling = (X * self.photoz_poly_coefs.T).sum(axis=1) / self.photoz_fid
        return photoz_scaling

    def _build_photoz_shift_matrix(self) -> np.ndarray:
        """Projection matrix mapping per-zbin dz shifts to per-feature dz shifts.

        Returns:
            Array of shape (n_features, n_zbins)
        """
        n_combo = len(self.zbin_combos)
        n_zbins = len(self.ng_zbin)
        n_coef_per_combo = self.photoz_poly_coefs.shape[1] // n_combo

        combo_weights = np.zeros((n_combo, n_zbins))
        for i, zbin_combo in enumerate(self.zbin_combos):
            if len(zbin_combo) == 1:
                combo_weights[i, zbin_combo[0] - 1] = 1.0
            else:
                a, b = zbin_combo
                w = self.ng_zbin[a] + self.ng_zbin[b]
                combo_weights[i, a - 1] = self.ng_zbin[a] / w
                combo_weights[i, b - 1] = self.ng_zbin[b] / w

        return np.repeat(combo_weights, n_coef_per_combo, axis=0)

    def _get_IA_fid(self):
        A_IA = 0.
        degree = self.IA_poly_coefs.shape[0] - 1
        X = np.vander(x=[A_IA], N=degree + 1, increasing=False)
        IA_fid = (X @ self.IA_poly_coefs).squeeze(0)
        return IA_fid

    def _get_baryon_fid(self):
        b_bary = 0.
        degree = self.baryon_poly_coefs.shape[0] - 1
        X = np.vander(x=[b_bary], N=degree + 1, increasing=False)
        baryon_fid = (X @ self.baryon_poly_coefs).squeeze(0)
        return baryon_fid

    def _get_photoz_fid(self):
        return self.photoz_poly_coefs[1]

    @staticmethod
    def _load_poly_coefs(kwargs) -> np.ndarray:
        assert "savepath" in kwargs
        assert kwargs["savepath"].endswith(".pt")
        return torch.load(kwargs["savepath"], weights_only=True).numpy()


    @staticmethod
    def mbias_correction(
            mbias_uncertainties_zbin,
            mean_mbias_zbin,
            zbin_combos,
            galaxy_weighting_zbin=None,
    ):
        """
        Perform a multiplicative bias correction to the scattering coefficients.

        Args:
            mbias_uncertainties_zbin: Nusance parameter for m-bias uncertainty
                in each redshift bin.
            mean_mbias_zbin: The mean m-bias in each redshift bin.
            zbin_combos:
            galaxy_weighting_zbin:
        """
        pass