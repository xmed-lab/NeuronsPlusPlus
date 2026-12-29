import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


# Preserve the released 576 category IDs. The HCP prediction head has an
# additional empty entry at index 576 that is not an annotation category.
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

category_to_id = {cat: idx for idx, cat in enumerate(ALL_CATEGORIES)}
num_classes = len(ALL_CATEGORIES)


def extract_categories_from_masks(mask_json_path, mode):
    """Collect zero-based class IDs per original clip index (mask_<id>_f<frame>)."""
    with open(mask_json_path) as f:
        masks = json.load(f)
    categories = {}
    for mask_key, labels in masks.items():
        clip = int(mask_key.split("_")[1])
        categories.setdefault(clip, set()).update(
            category_to_id[name] for name in labels.values() if name in category_to_id
        )
    print(f"{mode}: found {len(categories)} HCP clips")
    return {str(clip): sorted(categories[clip]) for clip in sorted(categories)}


def main():
    args = tasks.parser("Build HCP multi-label targets from mask JSON files.", "hcp", splits=True).parse_args()
    root = args.data_dir
    for mode in tasks.modes(args.mode):
        source = tasks.require_file(root / "masks" / f"mask_cls_dict_hcp_{mode}.json")
        categories = extract_categories_from_masks(source, mode)
        target = root / "blip2_annotation" / f"blip2_{mode}_caption_tag_category_id.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w") as f:
            json.dump(categories, f, indent=2)
        print(f"Saved {target}")


if __name__ == "__main__":
    main()
