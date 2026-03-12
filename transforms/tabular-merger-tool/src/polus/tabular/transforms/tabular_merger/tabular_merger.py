"""Tabular Merger."""
import enum
import functools as ft
import logging
import os
import pathlib
import sys
from collections import Counter
from typing import Any
from typing import Optional

import numpy as np
from tqdm import tqdm

try:
    import vaex
except ImportError:
    vaex = None  # type: ignore[assignment]

import pandas as pd

_use_pandas = vaex is None or sys.version_info >= (3, 13)

logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("POLUS_LOG", logging.INFO))
POLUS_TAB_EXT = os.environ.get("POLUS_TAB_EXT", ".arrow")


class Dimensions(str, enum.Enum):
    """File format of an output combined file."""

    Rows = "rows"
    Columns = "columns"
    Default = "rows"


def sorted_dataframe_list(x: list[Any]) -> list[Any]:
    """Reordering of list of dataframes based on the size.

    Args:
        x: List of vaex dataframes.

    Returns:
        sorted list of vaex dataFrame based on the size.
    """
    my_dict = dict(zip(x, [x[i].shape[0] for i in range(len(x))]))
    occurrences = dict(Counter(my_dict.values()).items())

    for k, v in my_dict.items():
        count = occurrences[v]
        if count > 1:
            increment = v + 1
            my_dict[k] = increment
            occurrences[v] = count - 1

    sorted_values = sorted(my_dict.values(), reverse=True)
    i = 0
    status = "Unknown"
    prf = []
    while status != "true":
        for o in sorted_values:
            for k, v in my_dict.items():
                if v == o:
                    status = "true"
                    prf.append(k)
                    i += 1

    return prf


def remove_files(curr_dir: pathlib.Path) -> None:
    """Delete intermediate hdf5 and yaml files in a working directory.

    Args:
        curr_dir: Path to the working directory.
    """
    for f in curr_dir.iterdir():
        if f.suffix in [".hdf5", ".yaml"]:
            f.unlink()


def _load_file_pandas(in_file: pathlib.Path) -> pd.DataFrame:
    """Load a single file into a pandas DataFrame."""
    p = pathlib.Path(in_file)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix in (".feather", ".arrow"):
        return pd.read_feather(p)
    if p.suffix == ".hdf5":
        return pd.read_hdf(p)
    msg = f"Unsupported file format: {p.suffix}"
    raise ValueError(msg)


def _sorted_dataframe_list_pandas(dfs: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Reorder list of DataFrames by size (largest first).

    For column merge; ties get lower keys.
    """
    sizes = [len(d) for d in dfs]
    size_by_idx = list(sizes)
    for s in set(sizes):
        indices_with_s = [i for i in range(len(dfs)) if size_by_idx[i] == s]
        if len(indices_with_s) > 1:
            for j, i in enumerate(indices_with_s):
                size_by_idx[i] = s - j  # tie-break so largest size still sorts first
    ordered_indices = sorted(
        range(len(dfs)),
        key=lambda i: size_by_idx[i],
        reverse=True,
    )
    return [dfs[i] for i in ordered_indices]


def _merge_files_pandas(  # noqa: C901, PLR0912, PLR0913, PLR0915
    inp_dir_files: list,
    strip_extension: bool,
    dim: Dimensions,
    same_rows: Optional[bool],
    same_columns: Optional[bool],
    map_var: Optional[str],
    out_path: pathlib.Path,
    curr_dir: pathlib.Path,
) -> None:
    """Pandas-based merge used when vaex is not available (e.g. Python 3.13)."""
    if dim == "columns" and same_rows:
        logger.info("Merging data with identical number of rows...")
        dfs: list[pd.DataFrame] = []
        headers: list[list[str]] = []
        for in_file in tqdm(inp_dir_files, total=len(inp_dir_files), desc="Loading"):
            df = _load_file_pandas(in_file).copy()
            df = df.rename(columns={c: in_file.stem + "_" + c for c in df.columns})
            headers.append(list(df.columns))
            dfs.append(df)
        common = set(headers[0]).intersection(*[set(h) for h in headers[1:]])
        if len(common) != 0:
            msg = "Duplicated column names in dataframes"
            raise ValueError(msg)
        df_final = dfs[0]
        for right in dfs[1:]:
            df_final = df_final.join(right, how="left")
        df_final.to_feather(out_path)

    elif dim == "columns" and not same_rows:
        if not map_var:
            msg = f"mapVar name should be defined {map_var}"
            raise ValueError(msg)
        dfs = []
        headers = []
        for in_file in tqdm(inp_dir_files, total=len(inp_dir_files), desc="Loading"):
            df = _load_file_pandas(in_file).copy()
            idx_col = [str(i) + "_" + str(p) for i, p in enumerate(df[map_var])]
            df["indexcolumn"] = idx_col
            rename = {
                c: in_file.stem + "_" + c
                for c in df.columns
                if c not in (map_var, "indexcolumn")
            }
            rename[map_var] = in_file.stem + "_" + map_var
            df = df.rename(columns=rename)
            headers.append(list(df.columns))
            dfs.append(df)
        dfs = _sorted_dataframe_list_pandas(dfs)
        common = set(headers[0]).intersection(*[set(h) for h in headers[1:]])
        if len(common) != 1 or "indexcolumn" not in common:
            msg = "Duplicated column names in dataframes"
            raise ValueError(msg)
        df_final = dfs[0]
        for right in dfs[1:]:
            df_final = df_final.merge(right, on="indexcolumn", how="left")
        df_final.to_feather(out_path)

    elif dim == "rows" and same_columns:
        logger.info("Getting all common headers in input files...")
        all_headers: list[list[str]] = []
        for in_file in inp_dir_files:
            df = _load_file_pandas(in_file)
            all_headers.append(list(df.columns))
        common_headers = set(all_headers[0]).intersection(
            *[set(h) for h in all_headers[1:]],
        )
        common_header_list: list[str] = list(common_headers)
        logger.info("Merging the data along rows...")
        dfs = []
        for in_file in tqdm(inp_dir_files, total=len(inp_dir_files), desc="Loading"):
            df = _load_file_pandas(in_file)[common_header_list].copy()
            outname = in_file.stem if strip_extension else in_file.name
            df["file"] = outname
            cols = ["file"] + [c for c in df.columns if c != "file"]
            df = df[cols]
            dfs.append(df)
        df_final = pd.concat(dfs, ignore_index=True)
        df_final.to_feather(out_path)

    else:
        logger.info("Merging the data along rows...")
        dfs = []
        for in_file in tqdm(inp_dir_files, total=len(inp_dir_files), desc="Loading"):
            df = _load_file_pandas(in_file).copy()
            if "file" in df.columns:
                df = df.drop(columns=["file"])
            outname = in_file.stem if strip_extension else in_file.name
            df["file"] = outname
            cols = ["file"] + [c for c in df.columns if c != "file"]
            df = df[cols]
            dfs.append(df)
        df_final = pd.concat(dfs, ignore_index=True)
        df_final.to_feather(out_path)

    remove_files(curr_dir)


def merge_files(  # noqa: PLR0915 PLR0912 PLR0913 C901
    inp_dir_files: list,
    strip_extension: bool,
    dim: Dimensions,
    same_rows: Optional[bool],
    same_columns: Optional[bool],
    map_var: Optional[str],
    out_dir: str,
) -> None:
    """Merge several tabular data files into a single file.

    Merge tabular files with vaex supported file formats into a single combined
    file using either row or column merging.

    The merged file can be saved into any of the vaex supported file format.

    Args:
        inp_dir_files: List of an input files.
        file_pattern : Pattern to parse input files.
        strip_extension:  True to remove csv from the filename in the output file.
        dim: To perform merging either `rows` or `columns` wise
        same_rows:  Only merge csv files with the same number of rows.
        same_columns: Check for common header and then perform merging of files
        with common column names.
        map_var: Variable Name used to join file column wise.
        out_dir:Path to output directory
    """
    out_path = pathlib.Path(out_dir).joinpath(f"merged{POLUS_TAB_EXT}")
    curr_dir = pathlib.Path(".").cwd()

    if _use_pandas:
        _merge_files_pandas(
            inp_dir_files,
            strip_extension,
            dim,
            same_rows,
            same_columns,
            map_var,
            out_path,
            curr_dir,
        )
        return

    # Case One: If merging by columns and have same number of rows:
    if dim == "columns" and same_rows:
        logger.info("Merging data with identical number of rows...")
        # Determine the number of output files, and a list of files to be merged
        # in each file
        dfs = []
        headers = []
        for in_file in tqdm(
            inp_dir_files,
            total=len(inp_dir_files),
            desc="Vaex loading of file",
        ):
            if in_file.suffix == ".csv":
                df = vaex.from_csv(in_file, chunk_size=100_000, convert=True)
                [df.rename(f, in_file.stem + "_" + f) for f in list(df.columns)]
                map_var = in_file.stem + "_" + map_var
            else:
                df = vaex.open(in_file, convert="bigdata.hdf5")
                [df.rename(f, in_file.stem + "_" + f) for f in list(df.columns)]
                map_var = in_file.stem + "_" + map_var
            headers.append(df.get_column_names())
            dfs.append(df)
            duplicate_columns = len(list(set(headers[0]).intersection(*headers)))

            if duplicate_columns == 0:
                df_final = ft.reduce(
                    lambda left, right: left.join(right, how="left"),
                    dfs,
                )
                df_final.export(out_path)
            else:
                ValueError("Duplicated column names in dataframes")

    # Case Two: If merging by columns and have different number of rows:
    elif dim == "columns" and not same_rows:
        if not map_var:
            msg = f"mapVar name should be defined {map_var}"
            raise ValueError(msg)

        dfs = []
        headers = []
        for in_file in tqdm(
            inp_dir_files,
            total=len(inp_dir_files),
            desc="Vaex loading of file",
        ):
            if in_file.suffix == ".csv":
                df = vaex.from_csv(in_file, chunk_size=100_000, convert=True)
                [
                    df.rename(f, in_file.stem + "_" + f)
                    for f in list(df.columns)
                    if f != map_var
                ]
                df.add_column(
                    "indexcolumn",
                    np.array(
                        [
                            str(i) + "_" + str(p)
                            for i, p in zip(
                                range(len(df[map_var].values)),
                                df[map_var].values,
                            )
                        ],
                    ),
                )
                df.rename(map_var, in_file.stem + "_" + map_var)
            else:
                df = vaex.open(in_file)
                [
                    df.rename(f, in_file.stem + "_" + f)
                    for f in list(df.columns)
                    if f != map_var
                ]
                df.add_column(
                    "indexcolumn",
                    np.array(
                        [
                            str(i) + "_" + str(p)
                            for i, p in zip(
                                range(len(df[map_var].values)),
                                df[map_var].values,
                            )
                        ],
                    ),
                )
                df.rename(map_var, in_file.stem + "_" + map_var)
            headers.append(df.get_column_names())
            dfs.append(df)
        dfs = sorted_dataframe_list(dfs)
        duplicate_columns = len(list(set(headers[0]).intersection(*headers)))
        if duplicate_columns == 1:
            df_final = ft.reduce(
                lambda left, right: left.join(
                    right,
                    how="left",
                    left_on="indexcolumn",
                    right_on="indexcolumn",
                    allow_duplication=False,
                ),
                dfs,
            )
            df_final.export(out_path)
        else:
            ValueError("Duplicated column names in dataframes")

    # Case Three: Merging along rows with unique headers
    elif dim == "rows" and same_columns:
        # Get the column headers
        logger.info("Getting all common headers in input files...")
        headers = []
        for in_file in inp_dir_files:
            df = vaex.open(in_file, convert="bigdata.hdf5")
            headers.append(list(df.columns))
        headers = list(set(headers[0]).intersection(*headers))
        logger.info(f"Unique headers: {headers}")
        logger.info("Merging the data along rows...")
        dfs = []
        for in_file in tqdm(
            inp_dir_files,
            total=len(inp_dir_files),
            desc="Vaex loading of file",
        ):
            if in_file.suffix == ".csv":
                df = vaex.from_csv(in_file, chunk_size=100_000, convert=True)
            else:
                df = vaex.open(in_file, convert="bigdata.hdf5")
            df = df[list(headers)]
            if "file" in list(df.columns):
                list(df.columns).remove("file")
            outname = in_file.stem if strip_extension else in_file.name
            df["file"] = np.repeat(outname, df.shape[0])
            dfs.append(df)
        df_final = vaex.concat(dfs)
        df_final = df_final[["file"] + [f for f in df_final.get_names() if f != "file"]]
        df_final.export(out_path)

    # Case four: Merging along rows without unique headers
    else:
        logger.info("Merging the data along rows...")
        dfs = []
        for in_file in tqdm(
            inp_dir_files,
            total=len(inp_dir_files),
            desc="Vaex loading of file",
        ):
            logger.info(f"loading file {in_file}")
            if in_file.suffix == ".csv":
                df = vaex.from_csv(in_file, chunk_size=100_000, convert=True)
            else:
                df = vaex.open(in_file)
            if "file" in list(df.columns):
                list(df.columns).remove("file")
            outname = in_file.stem if strip_extension else in_file.name
            df["file"] = np.repeat(outname, df.shape[0])
            dfs.append(df)
        df_final = vaex.concat(dfs)
        df_final = df_final[["file"] + [f for f in df_final.get_names() if f != "file"]]
        df_final.export(out_path)

    # Delete intermediate files in a working directory
    remove_files(curr_dir)
