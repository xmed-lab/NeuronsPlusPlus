import json
import numpy as np
from collections import Counter
from tqdm import tqdm

"""
从 GroundedSAM 的 mask JSON 中提取类别标签
生成 HCP 的 category_id JSON 文件
"""

# 配置
DATA_ROOT = '/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed'
MASK_ROOT = f'{DATA_ROOT}/masks'

# 预定义的类别列表（从 find_key_obj.py 的 all_list）
ALL_CATEGORIES = ['trunk', 'hoodie', 'railroad track', 'beach', 'bone', 'tag', 'water', 'baseball player', 'toy',
                  'thong', 'angelfish', 'helm', 'trailer', 'owl', 'man', 'clothing', 'rack', 'bag', 'pearl', 'tank',
                  'blazer', 'ground', 'tugboat', 'tie', 'fire ball', 'skier', 'excavator', 'bike', 'cage', 'pad',
                  'fingernail', 'center', 'grill', 'fire', 'hat', 'baby', 'landing gear', 'tunnel', 'eel', 'bale',
                  'sand', 'lobby', 'student', 'bison', 'mouse', 'strawberry', 'chihuahua', 'hamburger', 'tusk', 'nose',
                  'tug boat', 'necklace', 'crowd', 'tv', 'glasses', 'goat', 'car', 'fork', 'adult', 'blanket', 'rv',
                  'subway', 'construction site', 'card', 'surfer', 'arm', 'redwood', 'cloth', 'fall', 'sun', 'mouth',
                  'golf ball', 'event', 'ski', 'ball', 'edge', 'garage', 'leaf', 'cake', 'tank top', 'pirate', 'airport',
                  'donut', 'kick', 'plate', 'step', 'pose', 'wrist', 'house', 'door', 'wire', 'cap', 'hair', 'boulder',
                  'bridge', 'pant', 'scissor', 'court', 'phone', 'soccer ball', 'belt', 'color', 'art', 'sign', 'sailboat',
                  'headphone', 'woman', 'salad', 'bird', 'coffee cup', 'background', 'basketball', 'fighter jet', 'wheelchair',
                  'railroad', 'tray', 'cruise ship', 'airplane', 'substance', 'position', 'cheek', 'slice', 'fireplace',
                  'column', 'parking lot', 'paintbrush', 'whale shark', 'stick', 'mask', 'field', 'cupcake', 'truck', 'dock',
                  'dirt', 'mirror', 'tarp', 'bowl', 'firework', 'test tube', 'face', 'leather', 'dolphin', 'horse', 'bear',
                  'desk', 'back', 'hospital', 'printer', 'spoon', 'exercise', 'character', 'frisbee', 'screen', 'doorway',
                  'tennis ball', 'combine', 'tree', 'pencil', 'palm tree', 'microphone', 'valley', 'bra', 'drawing', 'meal',
                  'rock', 'deer', 'hill', 'coral reef', 'jetliner', 'brain', 'microscope', 'street', 'server rack', 'stocking',
                  'harvester', 'skyline', 'jacket', 'ship', 'motion', 'cell phone', 'knee', 'branch', 'bed', 'floor', 'swamp',
                  'lab coat', 'stack', 'air', 'brush', 'astronaut', 'locker', 'anemone', 'town', 'reef', 'overall', 'push up',
                  'collar', 'breakfast', 'hand', 'cherry blossom', 'roller coaster', 'road', 'light', 'mustache', 'rubble',
                  'dreadlock', 'shirt', 'steering wheel', 'coral', 'cow', 'weed', 'apple', 'gymnasium', 'child', 'bull', 'bun',
                  'bow', 'panda cub', 'instrument', 'leg', 'base', 'city', 'revolver', 'legging', 'doll', 'cart', 'vegetable',
                  'fountain', 'pen', 'dog', 'jean', 'game', 'sheep', 'paw', 'whale', 'sunflower', 'shuttle', 'golf', 'lipstick',
                  'seaweed', 'ice', 'antelope', 'living room', 'writing', 'hole', 'forest', 'tablet', 'paint', 'gazelle',
                  'bouquet', 'mangrove', 'camera', 'harbor', 'panda', 'path', 'rapid', 'train', 'compass', 'sky', 'woods',
                  'alga', 'turkey', 'box', 'number', 'dumbbell', 'stingray', 'surface', 'statue', 'vest', 'room', 'umbrella',
                  'balloon', 'precinct', 'nurse', 'fish', 'bat', 'beak', 'shark', 'duck', 'short', 'head', 'painting', 'karate',
                  'ice cream', 'vehicle', 'labrador retriever', 'speedometer', 'earth', 'guitar', 'machine', 'lake', 'dinner',
                  'pillar', 'blossom', 'shotgun', 'eye', 'range', 'world', 'golf course', 'shack', 'night', 'aquarium',
                  'counter top', 'couch', 'platter', 'bamboo', 'rose', 'liquid', 'iguana', 't - shirt', 'scuba diver', 'roof',
                  'shower', 'cattle', 'darkness', 'text', 'boat', 'tongue', 'fishing rod', 'juice', 'ocean', 'sweater', 'gun',
                  'mud', 'stable', 'cloud', 'shoulder', 'people', 'chicken', 'baseball field', 'melon', 'wing', 'hillside',
                  'paper', 'candle', 'housewife', 'wood', 'sling', 'apron', 'chair', 'station', 'finger', 'flame', 'comforter',
                  'push', 'dark', 'croissant', 'puppy', 'body', 'bridle', 'coffee maker', 'clock', 'plant', 'site', 'grass',
                  'skirt', 'syringe', 'egg', 'something', 'dresser', 'liberty', 'cliff', 'counter', 'suv', 'neck', 'market',
                  'towel', 'island', 'cigarette', 'sweatshirt', 'backpack', 'bush', 'yard', 'panel', 'hut', 'monkey', 'zoo',
                  'book', 'toilet', 'lip', 'butterfly', 'tail', 'elephant', 'shop', 'dress', 'jeep', 'explosion', 'beard',
                  'word', 'river', 'shelf', 'rifle', 'shore', 'stream', 'stomach', 'area', 'motorcycle', 'row', 'badge',
                  'mother', 'stand', 'piano', 'luggage', 'cup', 'track', 'hallway', 'wine', 'crane', 'television', 'sponge',
                  'wind', 'mountain', 'parrot fish', 'golf club', 'bill', 'girl', 'wheat', 'suspender', 'rod', 'sink', 'family',
                  'snow', 'pastry', 'hallows', 'stair', 'person', 'player', 'arrow', 'animal', 'tooth', 'father', 'table',
                  'slope', 'space station', 'parrotfish', 'combine harvester', 'boy', 'elevator', 'hammock', 'video', 'outfit',
                  'bench', 'top', 'bunker', 'bottle', 'server', 'rug', 'grain', 'tower', 'image', 'van', 'buffalo', 'restaurant',
                  'banana', 'soccer', 'jellyfish', 'penguin', 'heel', 'knife', 'gear', 'coffee', 'gravel', 'ice cream cone',
                  'smile', 'park', 'object', 'dollar', 'smoke', 'suitcase', 'flower', 'highway', 'tent', 'beanie', 'orange',
                  'pile', 'glove', 'computer', 'dough', 'cave', 'fruit', 'oven', 'ipad', 'tuxedo', 'laptop', 'footage',
                  'basketball hoop', 'scarf', 'lettuce', 'moon', 'board', 'present', 'piece', 'meat', 'caribbean', 'shoe',
                  'fern', 'mango', 'platform', 'storm', 'pilgrim', 'bottom', 'beer', 'office', 'quote', 'sidewalk', 'desert',
                  'hay', 'lion', 'crate', 'figurine', 'classroom', 'trash', 'panda bear', 'arch', 'barn', 'harness', 'flag',
                  'club', 'turtle', 'straw', 'marsh', 'wall', 'None', 'hay bale', 'building', 'window', 'suit', 'blueberry',
                  'rain', 'walkway', 'wheel', 'spacesuit', 'bread', 'mat', 'gym', 'village', 'waterfall', 'glass', 'tractor',
                  'bandage', 'data center', 'carriage', 'kitchen', 'bar', 'niagara falls', 'skateboard', 'butterfly fish',
                  'bookshelf', 'breast', 'bow tie', 'coat', 'wave', 'fence', 'trail', 'stair case', 'line', 'diver', 'food',
                  'canada', 'biker', 'hoop', 'espresso machine', 'cat', 'money', 'foot', 'snowboard', 'ant', 'pond', 'uniform',
                  'lynx', 'satellite', 'robe', 'ad', 'sunglasses', 'pizza', 'cobblestone']

# 创建类别到 ID 的映射
category_to_id = {cat: idx for idx, cat in enumerate(ALL_CATEGORIES)}
num_classes = len(ALL_CATEGORIES)

print("="*60)
print("HCP: 从 mask JSON 生成类别标签")
print("="*60)
print(f"类别总数: {num_classes}")


def extract_categories_from_masks(mask_json_path, mode):
    """
    从 mask JSON 中提取每个视频的类别列表
    返回: {video_id: [category_ids]}
    """
    print(f"\n处理 {mode} set...")

    with open(mask_json_path) as f:
        masks_json = json.load(f)

    # 统计每个视频的类别
    video_categories = {}

    for mask_key, label_dict in tqdm(masks_json.items(), desc=f"  提取 {mode} 类别"):
        # 解析 mask_key: "mask_123_f2" -> video_id=123, frame_id=2
        parts = mask_key.split('_')
        video_id = int(parts[1])

        if video_id not in video_categories:
            video_categories[video_id] = set()

        # 收集该帧的所有类别
        for label_idx, category_name in label_dict.items():
            if category_name in category_to_id:
                video_categories[video_id].add(category_to_id[category_name])

    # 转换为列表并排序
    result = {}
    for video_id in sorted(video_categories.keys()):
        result[str(video_id)] = sorted(list(video_categories[video_id]))

    print(f"  处理了 {len(result)} 个视频")

    # 统计
    num_categories_per_video = [len(cats) for cats in result.values()]
    print(f"  每视频平均类别数: {np.mean(num_categories_per_video):.1f}")
    print(f"  类别数范围: {min(num_categories_per_video)} - {max(num_categories_per_video)}")

    # 统计最常见的类别
    all_cats = []
    for cats in result.values():
        all_cats.extend(cats)
    cat_counter = Counter(all_cats)
    print(f"  最常见的 10 个类别:")
    for cat_id, count in cat_counter.most_common(10):
        print(f"    {ALL_CATEGORIES[cat_id]}: {count} 次")

    return result


# 处理 train 和 test
for mode in ['train', 'test']:
    mask_json_path = f'{MASK_ROOT}/mask_cls_dict_hcp_{mode}.json'

    # 提取类别
    category_dict = extract_categories_from_masks(mask_json_path, mode)

    # 保存
    output_path = f'{DATA_ROOT}/blip2_annotation/blip2_{mode}_caption_tag_category_id.json'
    with open(output_path, 'w') as f:
        json.dump(category_dict, f, indent=2)

    print(f"  ✓ 已保存: {output_path}")

print("\n" + "="*60)
print("完成！")
print("="*60)
