from typing import Type

import numpy as np

from nptyping.types._ndarray_meta import _NDArray


class NDArray(_NDArray, np.ndarray):
    """
    NDArray is a representation of numpy.ndarray.

    An Array with any dimensions of any size and any type:
    >>> NDArray
    NDArray[(typing.Any, ...), typing.Any]

    An array with 1 dimension of any size and any type:
    >>> from typing import Any
    >>> from nptyping import Int64
    >>> NDArray[Any]
    NDArray[(typing.Any,), typing.Any]

    An array with 1 dimension of size 3 and any type:
    >>> NDArray[3]
    NDArray[(3,), typing.Any]

    An array with any dimensions of any size and type int:
    >>> NDArray[Int64]
    NDArray[(typing.Any, ...), Int[64]]

    An array with 1 dimension of size 3 and type int:
    >>> NDArray[3, Int64]
    NDArray[(3,), Int[64]]

    An array with any dimensions of size 3 and type int:
    >>> NDArray[(3, ...), Int64]
    NDArray[(3, ...), Int[64]]

    An array with 3 dimensions of sizes 3, 3, 5 and type int:
    >>> NDArray[(3, 3, 5), Int64]
    NDArray[(3, 3, 5), Int[64]]

    """

    # These variables are to let typish know to use the custom checks.
    __instancecheck__ = None
    __subclasscheck__ = None

    @staticmethod
    def type_of(arr: np.ndarray) -> Type['NDArray']:
        """
        Return an nptyping.NDArray type T such that isinstance(arr, T).

        >>> NDArray.type_of(np.array([[1, 2], [3, 4.0]]))
        NDArray[(2, 2), Float[64]]

        :param arr: any numpy.ndarray.
        :return: a nptyping.NDArray.
        """
        from nptyping import Float, Int, Complex, Bool, UInt
    
        # Get the shape as a tuple
        shape = arr.shape
    
        # Map numpy dtypes to nptyping types
        dtype = arr.dtype
    
        if dtype.kind == 'f':  # floating point
            if dtype.itemsize == 2:
                nptyping_dtype = Float[16]
            elif dtype.itemsize == 4:
                nptyping_dtype = Float[32]
            elif dtype.itemsize == 8:
                nptyping_dtype = Float[64]
            else:
                nptyping_dtype = Float[64]  # default
        elif dtype.kind == 'i':  # signed integer
            if dtype.itemsize == 1:
                nptyping_dtype = Int[8]
            elif dtype.itemsize == 2:
                nptyping_dtype = Int[16]
            elif dtype.itemsize == 4:
                nptyping_dtype = Int[32]
            elif dtype.itemsize == 8:
                nptyping_dtype = Int[64]
            else:
                nptyping_dtype = Int[64]  # default
        elif dtype.kind == 'u':  # unsigned integer
            if dtype.itemsize == 1:
                nptyping_dtype = UInt[8]
            elif dtype.itemsize == 2:
                nptyping_dtype = UInt[16]
            elif dtype.itemsize == 4:
                nptyping_dtype = UInt[32]
            elif dtype.itemsize == 8:
                nptyping_dtype = UInt[64]
            else:
                nptyping_dtype = UInt[64]  # default
        elif dtype.kind == 'c':  # complex
            if dtype.itemsize == 8:
                nptyping_dtype = Complex[64]
            elif dtype.itemsize == 16:
                nptyping_dtype = Complex[128]
            else:
                nptyping_dtype = Complex[128]  # default
        elif dtype.kind == 'b':  # boolean
            nptyping_dtype = Bool
        else:
            # For any other types, use Any
            from typing import Any
            nptyping_dtype = Any
    
        # Return NDArray parameterized with shape and dtype
        return NDArray[shape, nptyping_dtype]
