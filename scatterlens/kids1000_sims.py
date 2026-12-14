import os
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from scatterlens.utils import create_zbin_combos

DATA_ROOT = "/net/alblas/data2/jliu/stkids_data"
_data_path = DATA_ROOT + "/KiDS-1000/MassMaps4JHD/"

class KiDS1000:
    smoothing_scale = 6.6
    smoothing_scale_unit = "arcmin"
    pixel_length = 2.344
    pixel_length_unit = "arcmin"
    region_indices = list(range(1, 19))
    zbin_indices = list(range(1, 6))
    _zbin_combo_to_ShapeNoise = {
        (1,): 0.270,
        (2,): 0.258,
        (3,): 0.273,
        (4,): 0.254,
        (5,): 0.270,
        (1, 2, 3, 4, 5): 0.265,
    }
    _zbin_combo_to_zrange = {
        (1,): "0.1-0.3",
        (2,): "0.3-0.5",
        (3,): "0.5-0.7",
        (4,): "0.7-0.9",
        (5,): "0.9-1.2",
        (1, 2, 3, 4, 5): "0.1-1.2",
    }
    region_MN = {
        1: (127, 115),
        2: (127, 221),
        3: (152, 255),
        4: (152, 255),
        5: (152, 255),
        6: (152, 255),
        7: (152, 255),
        8: (152, 255),
        9: (177, 255),
        10: (103, 255),
        11: (224, 253),
        12: (205, 252),
        13: (205, 251),
        14: (205, 250),
        15: (180, 250),
        16: (180, 250),
        17: (223, 253),
        18: (224, 159),
    }
    delta_mbias_zbin = { # m-bias uncertainty for each zbin
        1: 0.019,
        2: 0.020,
        3: 0.017,
        4: 0.012,
        5: 0.010,
    }
    ng_zbin = { # galaxy number density for each bin
        1: 0.62,
        2: 1.18,
        3: 1.85,
        4: 1.26,
        5: 1.31,
    }

    zbin_combos = create_zbin_combos(zbin_indices, r_max=2)
    zbin_combos.append((1, 2, 3, 4, 5))

    @staticmethod
    def has_region(region: int) -> bool:
        return 1 <= region <= 18

    @staticmethod
    def has_zbin_combo(zbin_combo: tuple[int, ...]) -> bool:
        return zbin_combo in KiDS1000.zbin_combos

    @staticmethod
    def get_shapenoise(zbin_combo: tuple[int, ...]) -> float:
        """Get the shape noise value for a given zbin combination. This function
        is only used when loading the simulation mass maps. For cross-zbin, the
        noise value is taken from the first zbin.
        """
        match len(zbin_combo):
            case 2:
                return KiDS1000._zbin_combo_to_ShapeNoise[(zbin_combo[0],)]
            case 1 | 5:
                return KiDS1000._zbin_combo_to_ShapeNoise[zbin_combo]
            case _:
                raise ValueError("zbin_combo must have length 1, 2, or 5.")

    @staticmethod
    def get_ZBcut(zbin_combo: tuple[int, ...]) -> str:
        """Get the ZBcut string for a given zbin combination. This function is
        only used when loading the simulation mass maps."""
        match len(zbin_combo):
            case 2:
                return f"ZBcut{KiDS1000._zbin_combo_to_zrange[(zbin_combo[0],)]}_X_ZBcut{KiDS1000._zbin_combo_to_zrange[(zbin_combo[1],)]}"
            case 1 | 5:
                return f"ZBcut{KiDS1000._zbin_combo_to_zrange[zbin_combo]}"
            case _:
                raise ValueError("zbin_combo must have length 1, 2, or 5.")


class CosmoSLICS(KiDS1000):
    simsname = "KiDS1000_CosmoSLICS"
    simspath = "MRres140.64arcs_100Sqdeg_SN{:g}_Mosaic_KiDS1000GpAM_zKiDS1000_{:s}_Cosmol{:d}"
    simspath_fid = "MRres140.64arcs_100Sqdeg_SN{:g}_Mosaic_KiDS1000GpAM_zKiDS1000_{:s}_Cosmolfid"
    mapfname = r"SN{:g}_Mosaic.KiDS1000GpAM.LOS{}R{:d}.SS2.816.Ekappa.npy"
    # cosmol_indices has to be in sync with _cosmologies
    cosmol_indices = list(range(25)) + [-1]
    LOS_indices = list(range(1, 51))
    param_ranges = {
        "Omega_m": [0.10, 0.55],
        "S_8": [0.60, 0.90],
        "h": [0.60, 0.82],
        "w_0": [-2.00, -0.50],
    }
    param_texlabels = [r"$\Omega_\mathrm{m}$", r"$S_8$", r"$h$", r"$w_0$"]

    @staticmethod
    def get_sim_massmap(
            cosmol: int,
            zbin_combo: tuple[int, ...],
            region: int,
            LOS: int,
    ) -> NDArray:
        assert (
            CosmoSLICS.has_cosmol(cosmol)
            and KiDS1000.has_region(region)
            and KiDS1000.has_zbin_combo(zbin_combo)
            and CosmoSLICS.has_LOS(LOS)
        ), "Validation failed for one or more inputs."

        shapenoise = KiDS1000.get_shapenoise(zbin_combo)
        zbcut = KiDS1000.get_ZBcut(zbin_combo)

        if cosmol==-1:
            simspath = CosmoSLICS.simspath_fid.format(shapenoise, zbcut)
        else:
            simspath = CosmoSLICS.simspath.format(shapenoise, zbcut, cosmol)

        massmap = np.load(
            os.path.join(
                _data_path, simspath,
                CosmoSLICS.mapfname.format(shapenoise, LOS, region),
            )
        )
        return massmap

    @staticmethod
    def get_fid_massmap(
            zbin_combo: tuple[int, ...],
            region: int,
            LOS: int,
    ) -> NDArray:
        massmap = CosmoSLICS.get_sim_massmap(
            cosmol=-1, zbin_combo=zbin_combo, LOS=LOS, region=region)
        return massmap

    @staticmethod
    def has_LOS(LOS: int) -> bool:
        return 1 <= LOS <= 50

    @staticmethod
    def has_cosmol(cosmol: int) -> bool:
        # SLICS simulation set has 25 wCDM cosmologies and one Lambda-CDM cosmology.
        # -1 points to fiducial cosmology
        return -1 <= cosmol <= 24

    @staticmethod
    def cosmology_info(cosmol: int | str | None=None):
        if cosmol:
            if isinstance(cosmol, str):
                assert cosmol == "fid"
                return _cosmologies.loc[25]

            if isinstance(cosmol, int):
                assert CosmoSLICS.has_cosmol(cosmol)
                if cosmol == -1:
                    return _cosmologies.loc[25]
                else:
                    return _cosmologies.loc[cosmol]
        else:
            return _cosmologies.loc[:25]


class SLICS(KiDS1000):
    if (1, 2, 3, 4, 5) in KiDS1000.zbin_combos:
        KiDS1000.zbin_combos.pop(KiDS1000.zbin_combos.index((1, 2, 3, 4, 5)))

    simsname = "KiDS1000_SLICS"
    simspath = "MRres140.64arcs_100Sqdeg_SNCycle_Mosaic_KiDS1000GpAM_zKiDS1000_{:s}"
    mapfname = r"SN{:g}_Mosaic.KiDS1000GpAM.LOS{}R{:d}n{:d}.SS2.816.Ekappa.npy"
    noise_indices = list(range(10))
    LOS_indices = list(range(74, 293))
    LOS_indices.pop(198 - 293) # LOS198 & LOS199 are corrupted
    LOS_indices.pop(199 - 293)

    @staticmethod
    def get_sim_massmap(
            zbin_combo: tuple[int, ...], region: int, LOS: int, n: int) -> NDArray:
        assert (
            KiDS1000.has_region(region)
            and KiDS1000.has_zbin_combo(zbin_combo)
            and SLICS.has_LOS(LOS)
            and SLICS.has_noise(n)
        ), "Validation failed for one or more inputs."
        shapenoise = KiDS1000.get_shapenoise(zbin_combo)
        zbcut = KiDS1000.get_ZBcut(zbin_combo)

        simspath = SLICS.simspath.format(zbcut)

        massmap = np.load(
            os.path.join(
                _data_path, simspath,
                SLICS.mapfname.format(shapenoise, LOS, region, n),
            )
        )
        return massmap

    @staticmethod
    def has_LOS(LOS: int) -> bool:
        return 74 <= LOS <= 292 and not LOS in (198, 199)

    @staticmethod
    def has_noise(n: int):
        return n in SLICS.noise_indices

    @staticmethod
    def cosmology_info():
        return _cosmologies.loc[26]


class IAMocks(KiDS1000):
    # IA mocks currently only have auto and cross-zbin combinations
    if (1, 2, 3, 4, 5) in KiDS1000.zbin_combos:
        KiDS1000.zbin_combos.pop(KiDS1000.zbin_combos.index((1, 2, 3, 4, 5)))

    _data_path = DATA_ROOT + "/KiDS-1000/IAMocks/"
    simsname = "KiDS1000_IAMocks"
    simspath = "MRres140.64arcs_IA{:.1f}_100Sqdeg_SN{:g}_NoMask_KiDS1000GpAM_zKiDS1000_{:s}_Cosmolfid"
    mapfname = "SN{:g}_test.KiDS1000GpAM.LOS{:d}.SS2.816.Ekappa.npy"
    region_MN = {"IA": (300, 300)}

    A_IA_values = list(map(float, range(-6, 7)))
    LOS_indices = list(range(1, 51))

    @staticmethod
    def has_A_IA(A_IA: int | float) -> bool:
        return float(A_IA) in IAMocks.A_IA_values

    @staticmethod
    def get_sim_massmap(
            A_IA: int | float,
            zbin_combo: tuple[int, ...],
            LOS: int,
            region: str="IA",
    ) -> NDArray:
        if region != "IA":
            raise ValueError("Please set region to 'IA' when loading IA mock mass maps")

        assert (
            IAMocks.has_A_IA(A_IA)
            and KiDS1000.has_zbin_combo(zbin_combo)
            and IAMocks.has_LOS(LOS)
        )
        zbcut = KiDS1000.get_ZBcut(zbin_combo)
        simspath = IAMocks.simspath.format(
            A_IA, KiDS1000.get_shapenoise(zbin_combo), zbcut,
        )
        massmap = np.load(
            os.path.join(
                IAMocks._data_path,
                simspath,
                IAMocks.mapfname.format(
                    KiDS1000.get_shapenoise(zbin_combo), LOS,
                ),
            )
        )
        return massmap

    @staticmethod
    def has_LOS(LOS: int) -> bool:
        return 1 <= LOS <= 50

    @staticmethod
    def cosmology_info():
        return CosmoSLICS.cosmology_info("fid")


class BaryonMocks(KiDS1000):
    # Baryon mocks currently only have auto and cross-zbin combinations
    if (1, 2, 3, 4, 5) in KiDS1000.zbin_combos:
        KiDS1000.zbin_combos.pop(KiDS1000.zbin_combos.index((1, 2, 3, 4, 5)))

    _data_path = DATA_ROOT + "/KiDS-1000/BaryonMocks/"
    simsname = "KiDS1000_BaryonMocks"
    simspath = "MRres140.64arcs_Bary{:s}_100Sqdeg_SN{:g}_Mosaic_KiDS1000GpAM_zKiDS1000_{:s}_Cosmolfid"
    mapfname = r"SN{:g}_Mosaic.KiDS1000GpAM.LOS{:d}R{:d}.SS2.816.Ekappa.npy"

    b_bary_values = [0., 1.] # Baryon OFF and ON
    LOS_indices = list(range(0, 10))

    @staticmethod
    def has_LOS(LOS: int) -> bool:
        return 0 <= LOS <= 9

    @staticmethod
    def has_b_bary(b_bary: float) -> bool:
        return b_bary in BaryonMocks.b_bary_values

    @staticmethod
    def get_sim_massmap(
            b_bary: float,
            zbin_combo: tuple[int, ...],
            region: int,
            LOS: int,
    ) -> np.ndarray:
        assert (
            BaryonMocks.has_b_bary(b_bary)
            and KiDS1000.has_zbin_combo(zbin_combo)
            and KiDS1000.has_region(region)
            and BaryonMocks.has_LOS(LOS)
        ), "Validation failed for one or more inputs."

        shapenoise = KiDS1000.get_shapenoise(zbin_combo)
        zbcut = KiDS1000.get_ZBcut(zbin_combo)

        simspath = BaryonMocks.simspath.format(
            "ON" if b_bary else "OFF", shapenoise, zbcut)

        massmap = np.load(
            os.path.join(
                BaryonMocks._data_path,
                simspath,
                BaryonMocks.mapfname.format(shapenoise, LOS, region),
            )
        )
        return massmap

    @staticmethod
    def cosmology_info():
        return CosmoSLICS.cosmology_info("fid")


class PhotoZMocks(KiDS1000):
    if (1, 2, 3, 4, 5) in KiDS1000.zbin_combos:
        KiDS1000.zbin_combos.pop(KiDS1000.zbin_combos.index((1, 2, 3, 4, 5)))

    dz_shifts = {  # in unit of sigma_z
        5: -0.8980,
        3: -0.2293,
        4:  0.2623,
        2:  0.8254,
    }
    dz_combos_1D = [(2,), (3,), (4,), (5,)]
    dz_combos_2D = [
        (2, 2),
        (2, 3),
        (2, 4),
        (2, 5),
        (3, 2),
        (3, 3),
        (3, 4),
        (3, 5),
        (4, 2),
        (4, 3),
        (4, 4),
        (4, 5),
        (5, 2),
        (5, 3),
        (5, 4),
        (5, 5),
    ]
    sigma_zs = {
        1: 0.0096,
        2: 0.0114,
        3: 0.0116,
        4: 0.0084,
        5: 0.0097,
    }
    mu_dz = np.array([0.000, 0.002, 0.013, 0.011, -0.006])
    cov_dz = np.array([
        [ 11.20,  2.600,  1.562,  0.056,  0.622],
        [ 2.600,  12.78,  4.081, -1.692, -0.214],
        [ 1.562,  4.081,  13.81, -1.139,  0.525],
        [ 0.056, -1.692, -1.139,  7.551,  3.054],
        [ 0.622, -0.214,  0.525,  3.054,  9.496],
    ]) * 1.e-5
    LOS_indices = [74,]

    _data_path = DATA_ROOT + "/KiDS-1000/PhotoZMocks/"
    simsname = "KiDS1000_PhotoZMocks"
    simspath = "MRres140.64arcs_{:s}_100Sqdeg_SN{:g}_Mosaic_KiDS1000GpAM_zKiDS1000_{:s}_Cosmolfid"
    mapfname = r"SN{:g}_Mosaic.KiDS1000GpAM.LOS{:d}R{:d}.SS2.816.Ekappa.npy"

    @staticmethod
    def get_sim_massmap(
            zbin_combo: tuple[int, ...],
            dz_combo: tuple[int, ...],
            region: int,
            LOS: int,
    ):
        assert (
                KiDS1000.has_zbin_combo(zbin_combo)
                and KiDS1000.has_region(region)
                and PhotoZMocks.has_LOS(LOS)
                and PhotoZMocks.has_dz_combo(zbin_combo, dz_combo)
        ), "Validation failed for one or more inputs."

        shapenoise = KiDS1000.get_shapenoise(zbin_combo)
        zbcut = KiDS1000.get_ZBcut(zbin_combo)
        dz_name = PhotoZMocks.get_dz_name(dz_combo)

        simspath = PhotoZMocks.simspath.format(
            dz_name, shapenoise, zbcut)

        massmap = np.load(
            os.path.join(
                PhotoZMocks._data_path,
                simspath,
                PhotoZMocks.mapfname.format(shapenoise, LOS, region),
            )
        )
        return massmap

    @staticmethod
    def has_dz_combo(zbin_combo: tuple[int, ...], dz_combo: tuple[int, ...]) -> bool:
        if len(zbin_combo) == 1:
            return dz_combo in PhotoZMocks.dz_combos_1D
        else:
            return dz_combo in PhotoZMocks.dz_combos_2D

    @staticmethod
    def has_LOS(LOS: int) -> bool:
        return LOS in PhotoZMocks.LOS_indices

    @staticmethod
    def cosmology_info():
        # TODO: check it is CosmoSLICS fid or SLICS cosmology
        return CosmoSLICS.cosmology_info("fid")

    @staticmethod
    def get_dz_name(dz_combo: tuple[int, ...]) -> str:
        """Get the dz string for a given dz combination. This function is
        only used when loading the simulation mass maps."""
        if len(dz_combo) == 1 or dz_combo[0] == dz_combo[1]:
            return f"dz{dz_combo[0]}"
        else:
            return f"dz{dz_combo[0]}_X_dz{dz_combo[1]}"



def _read_cosmologies_info() -> pd.DataFrame:
    fname = os.path.join(os.path.dirname(__file__), "data", "kids1000_cosmol.csv")
    df = pd.read_csv(
        fname, delimiter='\t', skiprows=1,
        names=['id', 'Omega_m', 'S_8', 'h', 'w_0', 'sigma_8', 'Omega_cdm'],
    )
    return df

_cosmologies = _read_cosmologies_info()
