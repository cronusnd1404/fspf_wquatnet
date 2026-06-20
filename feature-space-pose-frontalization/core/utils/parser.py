import os
import glob

from typing import TypeVar, Generic, get_args, Sequence, Any, Union, Optional

import argparse

K = TypeVar('K')
V = TypeVar('V')


class DictArgumentParser(argparse.Action, Generic[K, V]):

    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: Optional[Union[str, Sequence[Any]]], option_string: Optional[str] = None
    ):
        try:
            setattr(namespace, self.dest, dict())
            for value in values:
                key, val = value.split(':')
                key_type, val_type = get_args(self.__orig_class__)
                getattr(namespace, self.dest)[key_type(key)] = val_type(val)
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"Invalid format for argument '{self.dest}': {values}.") from e


class RecursivePathArgumentParser(argparse.Action):
    file_type = '*'

    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: Optional[Union[str, Sequence[Any]]], option_string: Optional[str] = None
    ):
        try:
            paths = []
            for value in values:
                if os.path.isdir(value):
                    for file in glob.iglob(os.path.join(value, f'**/*.{self.file_type}'), recursive=True):
                        paths.append(file)
                elif os.path.isfile(value):
                    paths.append(value)

            setattr(namespace, self.dest, paths)
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"Invalid format for argument '{self.dest}': {values}.") from e


class ModelRecursivePathArgumentParser(RecursivePathArgumentParser):
    file_type = 'pt'
