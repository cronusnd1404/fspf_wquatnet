import os
import re
from typing import Callable, Any, Iterator, TypeVar
import yaml


def read_csv(file_path: str, processor: Callable[[str], Any] = lambda el: el) -> list[Any]:
    read_list = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            elements = line.strip().rstrip('\n').split()
            read_list.append(processor(elements))

    return read_list


def save_csv(file_path: str, data: list, separator: str = ' '):
    with open(file_path, 'w', encoding='utf-8') as f:
        for el in data:
            f.write(separator.join(map(str, el)) + '\n')


T = TypeVar('T')


def batch_generator(data: list[T], batch_size: int) -> Iterator[list[T]]:
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]


def load_yaml(file_path: str) -> dict:
    loader = yaml.FullLoader
    tag = '!ENV'
    pattern = re.compile(r'.*?\${(\w+)}.*?')
    loader.add_implicit_resolver(tag, pattern, None)

    def constructor_env_variables(loader: yaml.FullLoader, node):
        value = loader.construct_scalar(node)
        match = pattern.findall(value)  # to find all env variables in line
        if match:
            full_value = value
            for g in match:
                full_value = full_value.replace(
                    f'${{{g}}}', os.environ.get(g, g)
                )
            return full_value
        return value

    loader.add_constructor(tag, constructor_env_variables)

    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.load(f, Loader=loader)
