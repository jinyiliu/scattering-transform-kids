import os
import re
import warnings
import torch
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from glob import glob
from typing import Sequence
from abc import abstractmethod

from scatterlens.scattering2d import Scattering2D
from scatterlens.wavelets import Morlet2D
from scatterlens.utils import mask_apodization
from scatterlens.mcmc import Hartlap_factor


def _get_Scattering2D_per_region(
        region_MN: dict[int | str, tuple[int, int]],
        padding: int=0,
        filterlib=None,
        **kwargs,
) -> dict[int, Scattering2D]:
    """Return a dict of Scattering2D instances for each region.

    Args:
        region_MN: The image size of each region.
        padding:
        filterlib: The scatterlens.library.FilterLibrary instance.
        **kwargs: The keyword arguments for initialising Scattering2D.
    """
    ret = {}
    for region in region_MN.keys():
        M, N = region_MN[region]
        if filterlib:
            filter_bank = filterlib.get_savepath(region=region)
        else:
            filter_bank = None
        ret[region] = Scattering2D(M=M, N=N, padding=padding, filter_bank=filter_bank, **kwargs)
    return ret


class _StLibrary:
    def __init__(
            self,
            libdir: os.PathLike | str,
            filterlib=None,
            masklib=None,
            mask: torch.Tensor | None=None,
            sims=None,
            padding: int=0,
            mask_correction: str="fsky",
            local_fsky_min: float=0.1,
            **St2Dkwargs):
        """Library to store the calculated coefficients for different
        cosmologies.

        Args:
            libdir: Directory to store the calculated coefficients.
            filterlib: The scatterlens.library.FilterLibrary instance. If None,
                will calculate the filters on the fly.
            masklib: The scatterlens.library.MaskLibrary instance. If None, will
                calculate the mask on the fly.
            mask: The mask to be applied when calculating the scattering coefficients.
            sims: Simulation class.
            **St2Dkwargs: The keyword arguments for initialising Scattering2D.
        """
        self.libdir = libdir
        self.filterlib = filterlib
        self.masklib = masklib
        self.mask = mask
        self.mask_correction = mask_correction
        self.local_fsky_min = local_fsky_min
        self.padding = padding
        if not os.path.exists(self.libdir):
            os.makedirs(self.libdir)

        if sims is not None:
            self.sims = sims
            self.masklib = masklib
            assert hasattr(sims, "get_sim_massmap")
            assert callable(sims.get_sim_massmap)
            assert hasattr(sims, "LOS_indices")
            assert hasattr(sims, "simsname")
            assert hasattr(sims, "region_MN")

            self.ST = _get_Scattering2D_per_region(
                region_MN=sims.region_MN,
                padding=padding,
                filterlib=filterlib,
                **St2Dkwargs,
            )


    @abstractmethod
    def get_savepath(self, **kwargs):
        """The savepath for computed scattering coefficients."""
        raise NotImplementedError("Define this function in the child class.")


    def calc_sim_scoef(self, **kwargs):
        """Calculate the scattering coefficients for all LOS according to the
        given zbin combination, region, and cosmology if for cosmology
        simulation set.

        Args:
            **kwargs: The keyword arguments for the simulation's
                `get_sim_massmap` method and `_StLibrary.get_savepath` method.
        """
        if not hasattr(self, "sims"):
            raise AttributeError

        savepath = self.get_savepath(**kwargs)

        region = kwargs["region"]

        images = torch.zeros(
            size=(len(self.sims.LOS_indices), *self.sims.region_MN[region]),
        )

        for i, LOS in enumerate(self.sims.LOS_indices):
            mass = self.sims.get_sim_massmap(**kwargs, LOS=LOS)
            images[i] = torch.from_numpy(mass)

        if self.masklib:
            # Prioritize the mask from masklib if masklib is given
            mask = self.masklib.get_savepath(region=region)
        else:
            if self.mask is not None:
                mask = self.mask
            else:
                mask = images[0] != 0.

        self.ST[region].scattering(
            images,
            mask=mask,
            mask_correction=self.mask_correction,
            local_fsky_min=self.local_fsky_min,
            savepath=savepath,
        )


    def _get_sim_scoef_from_paths(
            self,
            st_paths: Sequence[os.PathLike | str],
            LOS: Sequence[int] | None=None,
            region_weights: ArrayLike | str | None="auto",
            j_start: int | None=None,
            j_end: int | None=None,
            isotropic: bool=True,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            flatten: bool = True,
            return_type: str = "dict",
    ) -> dict | Sequence:
        """Return the scattering coefficients according to the given paths,
        averaging over the regions and LOS if given.

        Args:
            st_paths:
            LOS: The LOS indices to include. If None, include all LOS.
            region_weights: The weights for each region. If "auto", will use the
                sky areas from the MaskLibrary instance. If None, will use equal
                weights.
            j_start:
            j_end:
            isotropic: If True, will average over the orientation.
            drop_S0: If True, will drop S0 from the returned result.
            decorrelated_S2:
            flatten: If True, will flatten the returned result.
            return_type: "dict" or "sequence". If "dict", will return a dict
                with keys "S0", "S1", and "S2". If "sequence", will return a
                single sequence with S0, S1, and S2 concatenated.
        """
        assert return_type in ("dict", "sequence")
        if return_type == "sequence" and not flatten:
            flatten = True
            warnings.warn("Changing flatten to True. Only support return_type='sequence' when flatten=True.")

        if region_weights:
            if region_weights == "auto":
                assert hasattr(self, "masklib")
                region = [int(re.search(r"_R(\d+)", st_path).group(1)) for st_path in st_paths]
                region_weights = self.masklib.get_region_areas(region)
            else:
                assert len(region_weights) == len(st_paths)
        else:
            region_weights = [1.] * len(st_paths)


        if LOS:
            assert hasattr(self, "sims")
            if isinstance(LOS, int):
                LOS = [LOS]
            st_indices = [self.sims.LOS_indices.index(_LOS) for _LOS in LOS]
        else:
            st_indices = slice(None)

        coef = torch.load(
            os.path.join(self.libdir, st_paths[0]), weights_only=True)

        J, L = coef["S1"].shape[-2:]
        S0 = torch.zeros(size=(1, ))
        S1 = torch.zeros(size=(J, L))
        S2 = torch.zeros(size=(J, J, L, L))

        for st_path, region_weight in zip(st_paths, region_weights):
            coef = torch.load(
                os.path.join(self.libdir, st_path), weights_only=True)
            norm = region_weight / sum(region_weights)
            S0 += coef["S0"][st_indices].mean(dim=0) * norm
            S1 += coef["S1"][st_indices].mean(dim=0) * norm
            S2 += coef["S2"][st_indices].mean(dim=0) * norm

        end = j_end + 1 if j_end else None
        S1 = S1[j_start:end]
        S2 = S2[j_start:end, j_start:end]

        if isotropic:
            S1 = S1.mean(dim=-1)
            S2 = S2.mean(dim=(-2, -1))
            if decorrelated_S2:
                S2 = S2 / S1
        else:
            if decorrelated_S2:
                raise NotImplementedError

        if flatten:
            S0 = S0.flatten()
            S1 = S1.flatten()
            S2 = S2.flatten()
            S2 = S2[S2 != 0.]

        if return_type == "dict":
            if drop_S0:
                return {"S1": S1, "S2": S2}
            else:
                return {"S0": S0, "S1": S1, "S2": S2}

        if return_type == "sequence":
            if drop_S0:
                return torch.hstack((S1, S2))
            else:
                return torch.hstack((S0, S1, S2))


    def glob_in_libdir(self, fname_patt: str) -> str | list[str]:
        """Find the filename according to the given filename pattern."""
        matched = glob(pathname=fname_patt, root_dir=self.libdir)
        if not matched:
            raise FileNotFoundError
        else:
            if len(matched) > 1:
                return matched
            else:
                return matched[0]


class CosmolStLibrary(_StLibrary):
    def __init__(
            self,
            libdir: os.PathLike | str,
            filterlib=None,
            masklib=None,
            sims=None,
            padding: int=0,
            mask_correction: str="fsky",
            local_fsky_min: float=0.1,
            **St2Dkwargs):
        super().__init__(
            libdir=libdir,
            filterlib=filterlib,
            masklib=masklib,
            sims=sims,
            padding=padding,
            mask_correction=mask_correction,
            local_fsky_min=local_fsky_min,
            **St2Dkwargs,
        )
        self.fname = "SCOEF_{}_Cosmol{}_ZB{}_R{}.pt"


    def get_savepath(self, cosmol: int, zbin_combo: tuple[int, ...], region: int):
        """Return the savepath according to the given region, cosmology, and
        zbin combination."""
        if hasattr(self, "sims"):
            fname = self.fname.format(
                self.sims.simsname, "fid" if cosmol==-1 else cosmol,
                "u".join(str(zb) for zb in zbin_combo), region)
        else:
            fname_patt = "*_Cosmol{}_ZB{}_R{}.pt".format(
                "fid" if cosmol==-1 else cosmol,
                "u".join(str(zb) for zb in zbin_combo), region)
            fname = self.glob_in_libdir(fname_patt=fname_patt)

        savepath = os.path.join(self.libdir, fname)
        return savepath


    def calc_sim_scoef(
            self, cosmol: int, zbin_combo: tuple[int, ...], region: int):
        return super().calc_sim_scoef(
            cosmol=cosmol, zbin_combo=zbin_combo, region=region)


    def get_sim_scoef(
            self,
            cosmol: int | str,
            zbin_combo: tuple[int, ...],
            region: int | Sequence[int] | None=None,
            LOS: int | Sequence[int] | None=None,
            region_weights: ArrayLike | str | None="auto",
            j_start: int | None=None,
            j_end: int | None=None,
            isotropic: bool=True,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            flatten: bool=True,
            return_type: str="dict",
    ):
        """Return the scattering coefficients according to the given cosmology,
        zbin combination, averaging over the regions and LOS if given."""
        st_paths = []
        if region:
            if isinstance(region, int):
                region = [region]
            for _region in region:
                st_paths.append(self.get_savepath(cosmol, zbin_combo, _region))
        else: # Use all regions
            pathname = "*_Cosmol{}_ZB{}_*.pt".format(
                "fid" if cosmol == -1 else cosmol, "u".join(str(zb) for zb in zbin_combo))
            st_paths += self.glob_in_libdir(fname_patt=pathname)

        return super()._get_sim_scoef_from_paths(
            st_paths=st_paths,
            LOS=LOS,
            region_weights=region_weights,
            j_start=j_start,
            j_end=j_end,
            isotropic=isotropic,
            drop_S0=drop_S0,
            decorrelated_S2=decorrelated_S2,
            flatten=flatten,
            return_type=return_type,
        )


    def get_fid_scoef(
            self,
            zbin_combo: tuple[int, ...],
            region: int | Sequence[int] | None=None,
            LOS: int | Sequence[int] | None=None,
    ):
        return self.get_sim_scoef(
            cosmol="fid", zbin_combo=zbin_combo, region=region, LOS=LOS)


    def get_ml_training_set(
            self,
            region: ArrayLike | str | None=None,
            region_weights: ArrayLike | str | None="auto",
            j_start: int | None=None,
            j_end: int | None=None,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            savedir: str | os.PathLike | None=None,
            fname: str="ML_TrainingSet.pt",
    ) -> dict[str, torch.Tensor] | None:
        """Return the training set for emulation of scattering coefficients with
        cosmological parameters as input.

        Returns:
            A dict with keys "input" and "target", or None if savepath is given
            and the training set is saved to the given path.
        """
        assert hasattr(self, "sims")
        assert hasattr(self.sims, "cosmology_info")

        cosmologies = torch.tensor(self.sims.cosmology_info()[[
            "Omega_m", "S_8", "h", "w_0"
        ]].values)

        for cosmol_ind, cosmol in enumerate(self.sims.cosmol_indices):
            for zbin_combo_ind, zbin_combo in enumerate(self.sims.zbin_combos):
                scoef = self.get_sim_scoef(
                    cosmol=cosmol,
                    zbin_combo=zbin_combo,
                    region=region,
                    region_weights=region_weights,
                    LOS=None,
                    j_start=j_start,
                    j_end=j_end,
                    drop_S0=drop_S0,
                    isotropic=True,
                    flatten=True,
                    return_type="sequence",
                    decorrelated_S2=decorrelated_S2,
                )
                if "scoef_tensor" not in locals():
                    scoef_tensor = torch.zeros(size=(
                            len(self.sims.cosmol_indices),
                            len(self.sims.zbin_combos),
                            len(scoef),
                    ))
                scoef_tensor[cosmol_ind, zbin_combo_ind, :] = scoef

        scoef_tensor = scoef_tensor.flatten(start_dim=1, end_dim=2)

        training_set = {
            "input": cosmologies,
            "target": scoef_tensor,
        }

        if savedir:
            torch.save(training_set, os.path.join(savedir, fname))

        return training_set



class CovStLibrary(_StLibrary):
    def __init__(
            self,
            libdir: os.PathLike | str,
            filterlib=None,
            masklib=None,
            sims=None,
            padding: int=0,
            mask_correction: str="fsky",
            local_fsky_min: float=0.1,
            **St2Dkwargs):
        super().__init__(
            libdir=libdir,
            filterlib=filterlib,
            masklib=masklib,
            sims=sims,
            padding=padding,
            mask_correction=mask_correction,
            local_fsky_min=local_fsky_min,
            **St2Dkwargs,
        )
        self.fname = "SCOEF_{}_ZB{}_R{}_n{}.pt"


    def get_savepath(self, zbin_combo: tuple[int, ...], region: int, n: int):
        """Return the savepath according to the given region, noise cycle and
        zbin combination."""
        if hasattr(self, "sims"):
            fname = self.fname.format(
                self.sims.simsname, "u".join(str(zb) for zb in zbin_combo),
                region, n)
        else:
            fname_patt = "*_ZB{}_R{}_n{}.pt".format(
                "u".join(str(zb) for zb in zbin_combo), region, n)
            fname = self.glob_in_libdir(fname_patt=fname_patt)

        savepath = os.path.join(self.libdir, fname)
        return savepath


    def calc_sim_scoef(self, zbin_combo: tuple[int, ...], region: int, n: int):
        return super().calc_sim_scoef(
            zbin_combo=zbin_combo, region=region, n=n)


    def get_sim_scoef(
            self,
            zbin_combo: tuple[int, ...],
            n: int,
            region: int | Sequence[int] | None=None,
            LOS: int | Sequence[int] | None=None,
            region_weights: ArrayLike | str | None="auto",
            j_start: int | None=None,
            j_end: int | None=None,
            isotropic: bool=True,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            flatten: bool=True,
            return_type: str="dict",
    ):
        """Return the scattering coefficients according to the given zbin
        combination and noise cycle, averaging over the regions and LOS if given."""
        st_paths = []
        if region:
            if isinstance(region, int):
                region = [region]
            for _region in region:
                st_paths.append(self.get_savepath(zbin_combo, _region, n))
        else: # Use all regions
            pathname = "*_ZB{}_*_n{}.pt".format(
                "u".join(str(zb) for zb in zbin_combo), n)
            st_paths += self.glob_in_libdir(fname_patt=pathname)

        return super()._get_sim_scoef_from_paths(
            st_paths=st_paths,
            LOS=LOS,
            region_weights=region_weights,
            j_start=j_start,
            j_end=j_end,
            isotropic=isotropic,
            drop_S0=drop_S0,
            decorrelated_S2=decorrelated_S2,
            flatten=flatten,
            return_type=return_type,
        )

    def collect_flattened_scoef(
            self,
            zbin_combos: list[tuple[int, ...]],
            region: int | Sequence[int] | None=None,
            noise_indices: Sequence[int] | None=None,
            j_start: int | None=None,
            j_end: int | None=None,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
    ):
        """Collect the flattened scattering coefficients for the given zbin
        combinations, averaging over the regions if given.

        Returns:
            A torch.Tensor object of shape:
                (n_cycles * n_LOS, n_zbin_combo * n_scoef_per_zbin_combo).
        """
        if noise_indices is not None:
            assert all(self.sims.has_noise(n) for n in noise_indices)
        else:
            noise_indices = self.sims.noise_indices

        for n_ind, n in enumerate(noise_indices):
            for zbin_combo_ind, zbin_combo in enumerate(zbin_combos):
                for LOS_ind, LOS in enumerate(self.sims.LOS_indices):
                    scoef = self.get_sim_scoef(
                        zbin_combo=zbin_combo,
                        n=n,
                        region=region,
                        region_weights="auto",
                        LOS=LOS,
                        j_start=j_start,
                        j_end=j_end,
                        drop_S0=drop_S0,
                        isotropic=True,
                        flatten=True,
                        return_type="sequence",
                        decorrelated_S2=decorrelated_S2,
                    )
                    if "scoef_tensor" not in locals():
                        scoef_tensor = torch.zeros(size=(
                                len(noise_indices),
                                len(self.sims.LOS_indices),
                                len(zbin_combos),
                                len(scoef),
                        ), dtype=scoef.dtype)
                    scoef_tensor[n_ind, LOS_ind, zbin_combo_ind, :] = scoef

        scoef_tensor = scoef_tensor.flatten(start_dim=2, end_dim=3)
        scoef_tensor = scoef_tensor.flatten(start_dim=0, end_dim=1)
        return scoef_tensor


    def get_cov(
            self,
            zbin_combos: list[tuple[int]]=None,
            j_start: int | None=None,
            j_end: int | None=None,
            region: int | Sequence[int] | None=None,
            noise_indices: Sequence[int] | None=None,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            Hartlap_correction: bool=False,
            return_mean_dv: bool=False,
            savedir: str | None=None,
            fname: str="cov.pt",
    ):
        """Return the covariance matrix.

        Args:
            zbin_combos: List of zbin combinations to include. If None, will use all
            j_start:
            j_end:
            region:
            noise_indices:
            drop_S0:
            decorrelated_S2:
            Hartlap_correction: If True, will apply the Hartlap correction to
                the covariance matrix.
            return_mean_dv: If True, will return the mean data vector of the
                covariance dataset.
            savedir:
            fname:
        """
        assert hasattr(self, "sims")

        scoef_tensor = self.collect_flattened_scoef(
            zbin_combos=zbin_combos if zbin_combos else self.sims.zbin_combos,
            region=region,
            noise_indices=noise_indices,
            j_start=j_start,
            j_end=j_end,
            drop_S0=drop_S0,
            decorrelated_S2=decorrelated_S2,
        )
        cov = torch.cov(scoef_tensor.t())
        if Hartlap_correction:
            n_dv = scoef_tensor.shape[1]
            n_real = scoef_tensor.shape[0]
            cov *= Hartlap_factor(n_real, n_dv)

        if savedir:
            torch.save(cov, os.path.join(savedir, fname))

        if return_mean_dv:
            scoef_tensor = np.array(torch.mean(scoef_tensor, dim=0))
            return cov, scoef_tensor
        else:
            return cov


class IAStLibrary(_StLibrary):
    def __init__(
            self,
            libdir: os.PathLike | str,
            sims=None,
            padding: int=0,
            aposcale: float | None=None,
            apotype: str | None=None,
            mask_correction: str="fsky",
            local_fsky_min: float=0.1,
            **St2Dkwargs,
    ):
        if apotype:
            if not aposcale:
                raise ValueError
            self.apotype = apotype
            self.aposcale = aposcale
            mass = sims.get_sim_massmap(
                A_IA=0.,
                zbin_combo=sims.zbin_combos[0],
                LOS=sims.LOS_indices[0],
            )
            mask_ = np.array(mass != 0., dtype=np.float64)
            mask = torch.from_numpy(mask_apodization(
                mask_, sims.pixel_length, sims.pixel_length, aposcale, apotype,
            )).unsqueeze(0)
        else:
            mask = None

        super().__init__(
            libdir=libdir,
            filterlib=None,
            masklib=None,
            mask=mask,
            sims=sims,
            padding=padding,
            mask_correction=mask_correction,
            local_fsky_min=local_fsky_min,
            **St2Dkwargs,
        )
        self.fname = "SCOEF_IA{:.1f}_Cosmolfid_ZB{}.pt"


    def get_savepath(self, A_IA: int | float, zbin_combo: tuple[int, ...], region: str="IA"):
        if region != "IA":
            raise ValueError("Please set region to 'IA' for IAStLibrary.")

        if hasattr(self, "sims"):
            fname = self.fname.format(
                A_IA, "u".join(str(zb) for zb in zbin_combo))
        else:
            fname_patt = "*_IA{:.1f}_Cosmolfid_ZB{}.pt".format(
                A_IA, "u".join(str(zb) for zb in zbin_combo))
            fname = self.glob_in_libdir(fname_patt=fname_patt)

        savepath = os.path.join(self.libdir, fname)
        return savepath

    def calc_sim_scoef(
            self, A_IA: int | float, zbin_combo: tuple[int, ...]):
        return super().calc_sim_scoef(
            A_IA=A_IA, zbin_combo=zbin_combo, region="IA")

    def get_sim_scoef(
        self,
        A_IA: int | float,
        zbin_combo: tuple[int, ...],
        LOS: int | Sequence[int] | None=None,
        j_start: int | None=None,
        j_end: int | None=None,
        isotropic: bool=True,
        drop_S0: bool=True,
        decorrelated_S2: bool=True,
        flatten: bool=True,
        return_type: str="dict",
    ):
        st_paths = [self.get_savepath(A_IA, zbin_combo)]

        return super()._get_sim_scoef_from_paths(
            st_paths=st_paths,
            LOS=LOS,
            region_weights=None,
            j_start=j_start,
            j_end=j_end,
            isotropic=isotropic,
            drop_S0=drop_S0,
            decorrelated_S2=decorrelated_S2,
            flatten=flatten,
            return_type=return_type,
        )

    def collect_scoef_for_A_IA(
        self,
        A_IA_values: list[int | float],
        zbin_combos: list[tuple[int, ...]],
        j_start: int | None=None,
        j_end: int | None=None,
        isotropic: bool=True,
        drop_S0: bool=True,
        decorrelated_S2: bool=True,
        savedir: str | None=None,
        fname: str="IA_scoef.pt",
    ):
        """Collect the scattering coefficients for different IA values."""
        for A_IA_ind, A_IA in enumerate(A_IA_values):
            for zbin_combo_ind, zbin_combo in enumerate(zbin_combos):
                scoef = self.get_sim_scoef(
                    A_IA=A_IA,
                    zbin_combo=zbin_combo,
                    LOS=None,
                    j_start=j_start,
                    j_end=j_end,
                    drop_S0=drop_S0,
                    isotropic=isotropic,
                    decorrelated_S2=decorrelated_S2,
                    flatten=True,
                    return_type="sequence",
                )
                if "scoef_tensor" not in locals():
                    scoef_tensor = torch.zeros(size=(
                        len(A_IA_values),
                        len(zbin_combos),
                        len(scoef),
                    ))
                scoef_tensor[A_IA_ind, zbin_combo_ind, :] = scoef

        scoef_tensor = scoef_tensor.flatten(start_dim=1, end_dim=2)
        return scoef_tensor


    @staticmethod
    def fit_IA_polynomials(
            scoef_tensor: torch.Tensor,
            A_IA_values: list[float] | np.ndarray,
            degree: int=2,
            savedir: str | None=None,
            fname: str="IA_poly_coefs.pt",
    ):
        """Fit polynomials to scattering transform coefficients as a function
        of A_IA.

        Args:
            scoef_tensor: Scattering transform coefficients with shape
                (n_A_IA, n_coefficients).
            A_IA_values: The A_IA parameter values corresponding to each row of
                scoef_tensor.
            degree: Degree of the polynomial to fit. Default is 2 (quadratic).
            savedir:
            fname:

        Returns:
            Polynomial coefficients with shape (degree + 1, n_coefficients),
        """
        X = torch.vander(
            torch.tensor(A_IA_values), N=degree + 1, increasing=False)
        poly_coefs = torch.zeros(
            degree + 1, scoef_tensor.shape[1], dtype=torch.float32)

        for coef in range(scoef_tensor.shape[1]):
            y = scoef_tensor[:, coef]
            # Solve X * poly_coefs = y
            solution = torch.linalg.lstsq(X, y.unsqueeze(1))
            poly_coefs[:, coef] = solution.solution.squeeze()

        if savedir:
            torch.save(
                obj=poly_coefs,
                f=os.path.join(savedir, fname),
            )


class BaryonStLibrary(_StLibrary):
    def __init__(
            self,
            libdir: os.PathLike | str,
            filterlib=None,
            masklib=None,
            sims=None,
            padding: int=0,
            mask_correction: str="fsky",
            local_fsky_min: float=0.1,
            **St2Dkwargs,
    ):
        super().__init__(
            libdir=libdir,
            filterlib=filterlib,
            masklib=masklib,
            sims=sims,
            padding=padding,
            mask_correction=mask_correction,
            local_fsky_min=local_fsky_min,
            **St2Dkwargs,
        )
        self.fname = "SCOEF_Bary{:s}_Cosmolfid_ZB{:s}_R{:d}.pt"


    def get_savepath(
            self,
            b_bary: int | float,
            zbin_combo: tuple[int, ...],
            region: int,
    ):
        if hasattr(self, "sims"):
            fname = self.fname.format(
                "ON" if b_bary else "OFF",
                "u".join(str(zb) for zb in zbin_combo),
                region,
            )
        else:
            fname_patt = "*_Bary{:s}_Cosmolfid_ZB{:s}_R{:d}.pt".format(
                "ON" if b_bary else "OFF",
                "u".join(str(zb) for zb in zbin_combo),
                region,
            )
            fname = self.glob_in_libdir(fname_patt=fname_patt)

        savepath = os.path.join(self.libdir, fname)
        return savepath

    def calc_sim_scoef(
            self, b_bary: int | float, zbin_combo: tuple[int, ...], region: int):
        return super().calc_sim_scoef(
            b_bary=b_bary, zbin_combo=zbin_combo, region=region)

    def get_sim_scoef(
            self,
            b_bary: int | float,
            zbin_combo: tuple[int, ...],
            region: int | Sequence[int] | None=None,
            LOS: int | Sequence[int] | None=None,
            region_weights: ArrayLike | str | None="auto",
            j_start: int | None=None,
            j_end: int | None=None,
            isotropic: bool=True,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            flatten: bool=True,
            return_type: str="dict",
    ):
        st_paths = []
        if region:
            if isinstance(region, int):
                region = [region]
            for _region in region:
                st_paths.append(self.get_savepath(b_bary, zbin_combo, _region))
        else:  # Use all regions
            pathname = "*_Bary{:s}_Cosmolfid_ZB{:s}_*.pt".format(
                "ON" if b_bary else "OFF",
                "u".join(str(zb) for zb in zbin_combo),
            )
            st_paths += self.glob_in_libdir(fname_patt=pathname)

        return super()._get_sim_scoef_from_paths(
            st_paths=st_paths,
            LOS=LOS,
            region_weights=region_weights,
            j_start=j_start,
            j_end=j_end,
            isotropic=isotropic,
            drop_S0=drop_S0,
            decorrelated_S2=decorrelated_S2,
            flatten=flatten,
            return_type=return_type,
        )

    def collect_scoef_for_b_bary(
            self,
            b_bary_values: list[int | float],
            zbin_combos: list[tuple[int, ...]],
            region: int | Sequence[int] | None=None,
            LOS: int | Sequence[int] | None=None,
            j_start: int | None=None,
            j_end: int | None=None,
            isotropic: bool=True,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            savedir: str | None=None,
            fname: str="Baryon_scoef.pt",
    ):
        """Collect the scattering coefficients for BaryonON and BaryonOFF."""
        for b_bary_ind, b_bary in enumerate(b_bary_values):
            for zbin_combo_ind, zbin_combo in enumerate(zbin_combos):
                scoef = self.get_sim_scoef(
                    b_bary=b_bary,
                    zbin_combo=zbin_combo,
                    region=region,
                    region_weights="auto",
                    LOS=LOS,
                    j_start=j_start,
                    j_end=j_end,
                    drop_S0=drop_S0,
                    isotropic=isotropic,
                    decorrelated_S2=decorrelated_S2,
                    flatten=True,
                    return_type="sequence",
                )
                if "scoef_tensor" not in locals():
                    scoef_tensor = torch.zeros(size=(
                        len(b_bary_values),
                        len(zbin_combos),
                        len(scoef),
                    ), dtype=scoef.dtype)
                scoef_tensor[b_bary_ind, zbin_combo_ind, :] = scoef

        scoef_tensor = scoef_tensor.flatten(start_dim=1, end_dim=2)
        return scoef_tensor


    @staticmethod
    def fit_baryon_polynomials(
            scoef_tensor: torch.Tensor,
            b_bary_values: list[float] | np.ndarray,
            degree: int=1,
            savedir: str | None=None,
            fname: str="baryon_poly_coefs.pt",
    ):
        """Fit polynomials to scattering transform coefficients as a function
        of b_bary.

        Args:
            scoef_tensor: Scattering transform coefficients with shape
                (n_b_bary, n_coefficients).
            b_bary_values: The b_bary parameter values corresponding to each row
                of scoef_tensor.
            degree: Degree of the polynomial to fit. Default is 1 (linear).
            savedir:
            fname:

        Returns:
            Polynomial coefficients with shape (degree + 1, n_coefficients),
        """
        X = torch.vander(
            torch.tensor(b_bary_values), N=degree + 1, increasing=False)
        poly_coefs = torch.zeros(
            degree + 1, scoef_tensor.shape[1], dtype=torch.float32)

        for coef in range(scoef_tensor.shape[1]):
            y = scoef_tensor[:, coef]
            # Solve X * poly_coefs = y
            solution = torch.linalg.lstsq(X, y.unsqueeze(1))
            poly_coefs[:, coef] = solution.solution.squeeze()

        if savedir:
            torch.save(
                obj=poly_coefs,
                f=os.path.join(savedir, fname),
            )


class PhotoZStLibrary(_StLibrary):
    def __init__(
            self,
            libdir: os.PathLike | str,
            filterlib=None,
            masklib=None,
            sims=None,
            padding: int=0,
            mask_correction: str="fsky",
            local_fsky_min: float=0.1,
            **St2Dkwargs,
    ):
        super().__init__(
            libdir=libdir,
            filterlib=filterlib,
            masklib=masklib,
            sims=sims,
            padding=padding,
            mask_correction=mask_correction,
            local_fsky_min=local_fsky_min,
            **St2Dkwargs,
        )
        self.fname = "SCOEF_{:s}_Cosmolfid_ZB{:s}_R{:d}.pt"

    def get_savepath(
            self,
            zbin_combo: tuple[int, ...],
            dz_combo: tuple[int, ...],
            region: int,
    ):
        if hasattr(self, "sims"):
            fname = self.fname.format(
                self._get_dz_name(dz_combo),
                "u".join(str(zb) for zb in zbin_combo),
                region,
            )
        else:
            fname_patt = "*_{:s}_Cosmolfid_ZB{:s}_R{:d}.pt".format(
                self._get_dz_name(dz_combo),
                "u".join(str(zb) for zb in zbin_combo),
                region,
            )
            fname = self.glob_in_libdir(fname_patt=fname_patt)

        savepath = os.path.join(self.libdir, fname)
        return savepath

    def calc_sim_scoef(
            self,
            zbin_combo: tuple[int, ...],
            dz_combo: tuple[int, ...],
            region: int,
        ):
        return super().calc_sim_scoef(
            zbin_combo=zbin_combo, dz_combo=dz_combo, region=region)

    def get_sim_scoef(
            self,
            zbin_combo: tuple[int, ...],
            dz_combo: tuple[int, ...],
            region: int | Sequence[int] | None=None,
            LOS: int | Sequence[int] | None=None,
            region_weights: ArrayLike | str | None="auto",
            j_start: int | None=None,
            j_end: int | None=None,
            isotropic: bool=True,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            flatten: bool=True,
            return_type: str="dict",
    ):
        """Return the scattering coefficients for the given dz and zbin
        combination, averaging over the regions and LOS if given."""
        st_paths = []
        if region:
            if isinstance(region, int):
                region = [region]
            for _region in region:
                st_paths.append(self.get_savepath(zbin_combo, dz_combo, _region))
        else:  # Use all regions
            pathname = "*_{:s}_Cosmolfid_ZB{:s}_*.pt".format(
                self._get_dz_name(dz_combo),
                "u".join(str(zb) for zb in zbin_combo),
            )
            st_paths += self.glob_in_libdir(fname_patt=pathname)

        return super()._get_sim_scoef_from_paths(
            st_paths=st_paths,
            LOS=LOS,
            region_weights=region_weights,
            j_start=j_start,
            j_end=j_end,
            isotropic=isotropic,
            drop_S0=drop_S0,
            decorrelated_S2=decorrelated_S2,
            flatten=flatten,
            return_type=return_type,
        )

    def collect_scoef(
            self,
            zbin_combos: list[tuple[int, ...]],
            region: int | Sequence[int] | None=None,
            j_start: int | None=None,
            j_end: int | None=None,
            isotropic: bool=True,
            drop_S0: bool=True,
            decorrelated_S2: bool=True,
            savedir: str | None=None,
            fname: str="PhotoZ_scoef_dict.pkl",
    ) -> dict:
        """Collect the scattering coefficients."""
        if self.sims is None:
            raise RuntimeError(
                "PhotoZStLibrary.sims must be provided when using this function."
            )
        scoef_dict = {}
        for zbin_combo in zbin_combos:
            if len(zbin_combo) == 1:
                dz_combos = self.sims.dz_combos_1D
            else:
                dz_combos = self.sims.dz_combos_2D

            for i, dz_combo in enumerate(dz_combos):
                scoef = self.get_sim_scoef(
                    zbin_combo=zbin_combo,
                    dz_combo=dz_combo,
                    region=region,
                    region_weights="auto",
                    LOS=None,
                    j_start=j_start,
                    j_end=j_end,
                    drop_S0=drop_S0,
                    isotropic=isotropic,
                    decorrelated_S2=decorrelated_S2,
                    flatten=True,
                    return_type="sequence",
                )
                if zbin_combo not in scoef_dict:
                    # TODO: use torch.Tensor or numpy.array
                    scoef_dict[zbin_combo] = torch.zeros(
                        size=(len(dz_combos), len(scoef)), dtype=scoef.dtype)
                scoef_dict[zbin_combo][i, :] = scoef

        if savedir:
            import pickle
            with open(os.path.join(savedir, fname), "wb") as f:
                pickle.dump(scoef_dict, f)

        return scoef_dict


    def fit_photoz_polynomials(
            self,
            scoef_dict: dict[tuple, torch.Tensor],
            degree: int=1,
            savedir: str | None=None,
            fname: str="PhotoZ_poly_coefs.pt",
    ):
        from sklearn.linear_model import RANSACRegressor, LinearRegression
        from sklearn.exceptions import UndefinedMetricWarning
        warnings.filterwarnings(
            action="ignore",
            category=UndefinedMetricWarning,
        )

        assert hasattr(self, "sims")
        shifts = self.sims.dz_shifts
        sigma_zs = self.sims.sigma_zs
        ng = self.sims.ng_zbin
        n_sigma_zbin_combo = {  # RANSACRegressor parameter
            (1, 2): 1.0,
            (1, 3): 0.4,
            (1, 4): 0.05,
            (1, 5): 0.6,
            (2, 3): 0.8,
            (2, 4): 0.8,
            (2, 5): 0.8,
            (3, 4): 0.4,
            (3, 5): 3.0,
            (4, 5): 0.5,
        }

        blocks = []
        for zbin_combo in self.sims.zbin_combos:
            scoef = scoef_dict[zbin_combo]

            if len(zbin_combo) == 1:
                z, = zbin_combo
                x = torch.tensor([
                    shifts[dz] * sigma_zs[z] for (dz,) in self.sims.dz_combos_1D
                ], dtype=scoef.dtype)

            else:
                a, b = zbin_combo
                x = torch.tensor([
                    (
                        ng[a] * shifts[dz_i] * sigma_zs[a] +
                        ng[b] * shifts[dz_j] * sigma_zs[b]
                    ) / (ng[a] + ng[b])
                    for dz_i, dz_j in self.sims.dz_combos_2D
                ], dtype=scoef.dtype)

            X = torch.vander(x, N=degree + 1, increasing=False)
            poly = torch.zeros(degree + 1, scoef.shape[1], dtype=scoef.dtype)

            if len(zbin_combo) == 1:
                for c in range(scoef.shape[1]):
                    poly[:, c] = torch.linalg.lstsq(
                        X, scoef[:, c].unsqueeze(1)
                    ).solution.squeeze()
            else:
                X_np = X.numpy()
                for c in range(scoef.shape[1]):
                    y = scoef[:, c].numpy()

                    # Define residual threshold
                    n_sigma = n_sigma_zbin_combo[zbin_combo]
                    _ols = LinearRegression(fit_intercept=False).fit(X_np, y)
                    _resid = y - _ols.predict(X_np)
                    _scale = 1.4826 * np.median(
                        np.abs(_resid - np.median(_resid)))
                    if _scale == 0:
                        _scale = np.std(resid)
                    thresh = n_sigma * _scale


                    ransac = RANSACRegressor(
                        estimator=LinearRegression(fit_intercept=False),
                        min_samples=min(degree + 2, X_np.shape[0]),
                        residual_threshold=thresh,
                        random_state=0,
                    ).fit(X_np, y)
                    poly[:, c] = torch.from_numpy(
                        ransac.estimator_.coef_).to(poly.dtype)

            blocks.append(poly)

        poly_coefs = torch.cat(blocks, dim=1)

        if savedir:
            torch.save(poly_coefs, os.path.join(savedir, fname))

        return poly_coefs


    @staticmethod
    def _get_dz_name(dz_combo: tuple[int, ...]) -> str:
        """Get the dz string for a given dz combination.

        Notes:
            This function is only used when loading the scattering coefficients.
            This function differs from the PhotoZMocks.get_dz_name in
            scatterlens.kids1000_sims module.
        """
        if len(dz_combo) == 1:
            return f"dz{dz_combo[0]}"
        else:
            return f"dz{dz_combo[0]}_X_dz{dz_combo[1]}"



class FilterLibrary:
    def __init__(
            self, libdir: os.PathLike | str,
            J: int | None=None, L: int | None=None,
            dtype: torch.dtype | None=None,
            region_MN: dict[int, tuple[int, int]] | None=None,
            padding: int=0,
            Q: float=3. / 5. * np.pi,
            sigma_0: float=0.8,
            dilation_factor: float=2.0,
    ):
        """Library to store the filters in different regions."""
        self.libdir = libdir
        if not os.path.exists(self.libdir):
            os.makedirs(self.libdir)

        if (
                region_MN is not None and
                not len(os.listdir(self.libdir)) == len(region_MN)
        ):
            if J and L and dtype:
                self.J = J
                self.L = L
                self.fname = "Morlet2Dfilters_R{}_M{}N{}J{}L{}_{}.pt"
                for region in region_MN.keys():
                    M, N = region_MN[region]
                    if padding:
                        M += 2*padding
                        N += 2*padding
                    fb = Morlet2D(M, N, J, L, Q, sigma_0, dilation_factor).gen_filter_bank(dtype=dtype)
                    torch.save(fb, os.path.join(
                        libdir, self.fname.format(
                            region, M, N, J, L, str(dtype).split('.')[-1]))
                    )
            else:
                raise ValueError("J and L must not be None when `region_MN` is given.")


    def get_savepath(self, region: int):
        pathname = f"*_R{region}_*.pt"
        matched = glob(pathname=pathname, root_dir=self.libdir)
        if not matched:
            raise FileNotFoundError
        else:
            fname = matched[0]

        savepath = os.path.join(self.libdir, fname)
        return savepath



class MaskLibrary:
    def __init__(
            self, libdir: os.PathLike | str,
            apotype: str | None=None,
            aposcale: float | None=None,
            dtype: torch.dtype | None=None,
            sims=None,
    ):
        """Library to store the masks for different regions.

        Notes:
            MaskLibrary does not provide padding option as the Scattering2D
            class will handle both image and mask paddings.
        """
        self.libdir = libdir
        if not os.path.exists(self.libdir):
            os.makedirs(self.libdir)

        if (
                sims is not None and
                not os.path.exists(os.path.join(self.libdir, "Sky_Areas.txt"))
        ):
            assert hasattr(sims, "get_fid_massmap")
            assert callable(sims.get_fid_massmap)
            assert hasattr(sims, "region_MN")
            assert hasattr(sims, "pixel_length")

            self.fname = "Mask_R{}_M{}N{}.pt"

            pixel_area = (sims.pixel_length / 60) ** 2 # square degree
            df = pd.DataFrame.from_dict(
                sims.region_MN, orient="index", columns=["M", "N"])
            sky_area = []

            for region in sims.region_MN.keys():
                mass = sims.get_fid_massmap(zbin_combo=sims.zbin_combos[0], LOS=1, region=region)
                mask_ = np.array(mass != 0., dtype=np.float64)

                sky_area.append(mask_.sum() * pixel_area)
                if apotype is not None:
                    if aposcale is None:
                        raise ValueError
                    else:
                        mask = torch.from_numpy(mask_apodization(
                            mask_, sims.pixel_length, sims.pixel_length, aposcale, apotype,
                        )).unsqueeze(0)
                else:
                    mask = torch.from_numpy(mask_[None, :, :])

                if mask.dtype != dtype:
                    mask = mask.to(dtype)

                torch.save(mask, os.path.join(
                    libdir, self.fname.format(region, *sims.region_MN[region]))
                )

            df["Area[deg2]"] = sky_area
            df.to_csv(
                os.path.join(self.libdir, "Sky_Areas.txt"),
                sep="\t", index=True, header=True, float_format="%.6f",
            )

        self._areas = pd.read_csv(
            os.path.join(self.libdir, "Sky_Areas.txt"),
            sep="\t", index_col=0,
        )


    def get_savepath(self, region: int):
        pathname = f"*_R{region}_*.pt"
        matched = glob(pathname=pathname, root_dir=self.libdir)
        if not matched:
            raise FileNotFoundError
        else:
            fname = matched[0]

        savepath = os.path.join(self.libdir, fname)
        return savepath

    def get_region_areas(self, region: Sequence[int] | int):
        ret = []
        for _region in region:
            ret.append(float(self._areas.loc[_region]["Area[deg2]"]))
        return ret