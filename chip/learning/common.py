# Copyright 2024 Tencent. See docs/licenses/ncp.txt for licensing details.
from collections import OrderedDict

from gym.spaces import Box, Discrete, MultiBinary, MultiDiscrete
from gym.spaces import Dict as GymDict
from gym.spaces import Tuple as GymTuple
from gymnasium.spaces import Box as GymnasiumBox
from gymnasium.spaces import Dict as GymnasiumDict
from gymnasium.spaces import Discrete as GymnasiumDiscrete
from gymnasium.spaces import MultiBinary as GymnasiumMultiBinary
from gymnasium.spaces import MultiDiscrete as GymnasiumMultiDiscrete
from gymnasium.spaces import Tuple as GymnasiumTuple


def pack_sequence_as_structure_like_gym_space(gym_sp, flat_seq):
    """Pack sequence as tf.nest compatible structure like the given gym space.

    NOTE:
      It respects the gym.spaces.Dict (which is an OrderedDict internally) order,
        which is different from the behaviour of tf.nest.pack_sequence_as, be
        cautious!

    Args:
      gym_sp:
      flat_seq:

    Returns:
      A structure filled with `flat_seq` in order.
    """
    if type(gym_sp) in [
        Discrete,
        MultiDiscrete,
        Box,
        MultiBinary,
        GymnasiumDiscrete,
        GymnasiumMultiDiscrete,
        GymnasiumBox,
        GymnasiumMultiBinary,
    ]:
        return flat_seq
    if isinstance(gym_sp, (GymTuple, GymnasiumTuple)):
        return tuple([pack_sequence_as_structure_like_gym_space(sp, elem) for sp, elem in zip(gym_sp.spaces, flat_seq)])
    if isinstance(gym_sp, (GymDict, GymnasiumDict)):
        # GymDict assures an internal OrderedDict
        return OrderedDict(
            [
                (key, pack_sequence_as_structure_like_gym_space(sp, elem))
                for key, sp, elem in zip(gym_sp.spaces.keys(), gym_sp.spaces.values(), flat_seq)
            ]
        )
    raise NotImplementedError("Unsupported gym space: {}".format(gym_sp))
