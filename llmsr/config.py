# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Configuration of a LLMSR experiments
."""
from __future__ import annotations

import dataclasses
from typing import Type
import os

from llmsr import sampler
from llmsr import evaluator


@dataclasses.dataclass(frozen=True)
class ExperienceBufferConfig:
    """Configures Experience Buffer parameters.
    
    Args:
        functions_per_prompt (int): Number of previous hypotheses to include in prompts
        num_islands (int): Number of islands in experience buffer for diversity
        reset_period (int): Seconds between weakest island resets
        cluster_sampling_temperature_init (float): Initial cluster softmax sampling temperature
        cluster_sampling_temperature_period (int): Period for temperature decay
    """
    functions_per_prompt: int = 2          # 从经验缓冲区中提取的先前假设数量，用于构建提示
    num_islands: int = 10                  # 经验缓冲区中的岛屿数量
    reset_period: int = 4 * 60 * 60         # 最弱岛屿重置的周期，单位秒
    cluster_sampling_temperature_init: float = 0.1         # 初始聚类软最大采样温度
    cluster_sampling_temperature_period: int = 30_000      # 温度衰减的周期


@dataclasses.dataclass(frozen=True)         # frozen创建只读的数据类 - 实例创建后字段值不能被修改
class Config:
    """Configuration for LLMSR experiments.
   
   Args:
       experience_buffer: Evolution multi-population settings
       num_samplers (int): Number of parallel samplers
       num_evaluators (int): Number of parallel evaluators
       samples_per_prompt (int): Number of hypotheses per prompt
       evaluate_timeout_seconds (int): Hypothesis evaluation timeout
       use_api (bool): API usage flag
   """
    experience_buffer: ExperienceBufferConfig = dataclasses.field(default_factory=ExperienceBufferConfig) # default_factory指定默认工厂，每次创建新对象都调用ExperienceBufferConfig构造函数生成一个新实例
    num_samplers: int = 1               # 并行采样器的数量
    num_evaluators: int = 1             # 并行评估器的数量
    samples_per_prompt: int = 4         # 大模型根据提示生成的新骨架数量
    evaluate_timeout_seconds: int = 30  # 假设评估超时时间，单位秒
    use_api: bool = False               # API使用标志
    api_model: str = "gpt-3.5-turbo"    # API模型名称


@dataclasses.dataclass()        # 依赖注入配置类,存储类类型（不是实例），在运行时创建对象
class ClassConfig:
    llm_class: Type[sampler.LLM]                  # 指定语言模型采样器的实现类
    sandbox_class: Type[evaluator.Sandbox]        # 指定代码执行沙箱的实现类
