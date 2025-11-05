"""
认知结果存储目录 - 用于存储训练生成的结果文件
此目录为数据存储目录，不包含Python代码
"""

# 这是一个数据目录，不需要导出任何Python对象
__all__ = []

def get_storage_info():
    """获取存储目录信息"""
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return {
        'purpose': '存储认知训练生成的结果文件',
        'directory': current_dir,
        'file_types': ['.json', '.pkl', '.csv', '.txt', '.png'],
        'note': '此目录用于数据持久化，非Python模块'
    }