def debug_save_parameters(func):
    """调试保存参数的装饰器 - 增强版本"""

    def wrapper(self, trainer, graph, concept_list, compression_ranking, migration_ranking, learning_profile=None,
                **kwargs):
        print(f"🔍 调试保存参数:")
        print(f"  trainer 类型: {type(trainer)}")
        print(f"  位置参数数量: 5")
        print(f"  关键字参数: {list(kwargs.keys())}")
        print(f"  learning_profile: {learning_profile is not None}")
        print(f"  current_mode: {getattr(self, 'current_mode', 'unknown')}")

        # 检查方法签名
        import inspect
        sig = inspect.signature(func)
        print(f"  方法签名: {sig}")

        return func(self, trainer, graph, concept_list, compression_ranking, migration_ranking, learning_profile,
                    **kwargs)

    return wrapper

