"""Two kinds of failure, kept separate on purpose.

InputError  - the bet file is malformed (typo, missing field, odds <= 1).
              Fix the file; nothing is logged.
CannotPrice - the input is valid but there is not enough reference data
              (or no defensible model) to price the bet. This is a
              legitimate answer: it is reported and logged.
"""


class InputError(ValueError):
    pass


class CannotPrice(Exception):
    pass
