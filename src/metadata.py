import polars as pl

from pathlib import Path


class MetaData:
    def __init__(
        self,
        path: Path | str,
        apt: str = "apt",
        fuel: str = "fuel",
        flightlist: str = "flightlist",
        suffix: str = "_train",
        filetype: str = ".parquet",
    ) -> None:
        # apt, fuel, flightlist {_train, _rank}
        self.path = path if isinstance(path, Path) else Path(path)
        self.apt = self.path / Path(apt + filetype)
        self.fuel = self.path / Path(fuel + suffix + filetype)
        self.flightlist = self.path / Path(flightlist + suffix + filetype)

        self.loaded = False
        
        self.load() # load automatically

    def load(self) -> None:
        self.apt_data = pl.read_parquet(self.apt)
        self.fuel_data = pl.read_parquet(self.fuel)
        self.flightlist_data = pl.read_parquet(self.flightlist)

        self.loaded = True
        return


if __name__ == "__main__":
    meta_train = MetaData(path="data", suffix="_train")

    meta_train.load()

    print("apt_data:")
    print(meta_train.apt_data.sample(10))

    print("fuel_data:")
    print(meta_train.fuel_data.sample(10))

    print("flightlist_data:")
    print(meta_train.flightlist_data.sample(10))
