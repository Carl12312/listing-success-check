"""Seller-friendly names and search keywords for the Olist product categories."""

from __future__ import annotations

CATEGORIES = {
    "agro_industry_and_commerce": ("Agriculture & farming supplies", "farm, seeds, fertiliser, livestock"),
    "air_conditioning": ("Air conditioning & fans", "aircon, fan, cooler, heater"),
    "art": ("Art", "painting, canvas, prints, sculpture"),
    "arts_and_craftmanship": ("Arts & crafts", "craft, handmade, sewing, knitting"),
    "audio": ("Audio", "headphones, earphones, speaker, microphone"),
    "auto": ("Car accessories", "car, vehicle, motorbike, tyre, car parts"),
    "baby": ("Baby products", "baby, stroller, bottle, nursery"),
    "bed_bath_table": ("Bed, bath & table linen", "towel, bedsheet, pillow, blanket, tablecloth"),
    "books_general_interest": ("Books", "book, novel, magazine"),
    "books_imported": ("Imported books", "book, foreign book, english book"),
    "books_technical": ("Technical books", "textbook, manual, study book"),
    "cds_dvds_musicals": ("CDs, DVDs & musicals", "cd, dvd, album, film"),
    "christmas_supplies": ("Christmas supplies", "christmas tree, ornament, xmas, festive"),
    "cine_photo": ("Cameras & photography", "camera, lens, tripod, photo"),
    "computers": ("Computers", "laptop, desktop, pc, notebook"),
    "computers_accessories": ("Computer accessories", "mouse, keyboard, cable, usb, monitor"),
    "consoles_games": ("Video games & consoles", "playstation, xbox, nintendo, game"),
    "construction_tools_construction": ("Construction tools", "drill, cement, building, hardware"),
    "construction_tools_lights": ("Lighting fixtures", "lamp, bulb, led, light"),
    "construction_tools_safety": ("Safety equipment", "helmet, gloves, safety, protective"),
    "cool_stuff": ("Novelty & gift items", "gadget, novelty, collectible, gift idea"),
    "costruction_tools_garden": ("Garden construction tools", "shovel, hose, lawn, garden hardware"),
    "costruction_tools_tools": ("Hand tools", "hammer, screwdriver, wrench, toolbox"),
    "diapers_and_hygiene": ("Diapers & hygiene", "diaper, nappy, wipes, hygiene"),
    "drinks": ("Drinks", "juice, soda, beverage, water"),
    "dvds_blu_ray": ("DVDs & Blu-ray", "dvd, blu-ray, movie"),
    "electronics": ("Electronics", "charger, battery, gadget, electronic"),
    "fashio_female_clothing": ("Women's clothing", "dress, blouse, skirt, women"),
    "fashion_bags_accessories": ("Bags & fashion accessories", "handbag, wallet, belt, sunglasses"),
    "fashion_childrens_clothes": ("Children's clothing", "kids clothes, children, boys, girls"),
    "fashion_male_clothing": ("Men's clothing", "shirt, trousers, jacket, men"),
    "fashion_shoes": ("Shoes", "shoes, sneakers, sandals, boots"),
    "fashion_sport": ("Sportswear", "activewear, gym clothes, jersey, tracksuit"),
    "fashion_underwear_beach": ("Underwear & swimwear", "underwear, bikini, swimsuit, lingerie"),
    "fixed_telephony": ("Landline phones", "landline, telephone, cordless phone"),
    "flowers": ("Flowers", "flowers, bouquet, plants"),
    "food": ("Food", "snacks, groceries, chocolate, coffee"),
    "food_drink": ("Food & drink", "groceries, beverages, sauces, tea"),
    "furniture_bedroom": ("Bedroom furniture", "bed frame, wardrobe, nightstand"),
    "furniture_decor": ("Furniture & home decor", "decor, shelf, frame, vase, rug"),
    "furniture_living_room": ("Living room furniture", "sofa, couch, coffee table, tv stand"),
    "furniture_mattress_and_upholstery": ("Mattresses & upholstery", "mattress, cushion, upholstery"),
    "garden_tools": ("Garden tools & supplies", "garden, plant pot, watering, outdoor"),
    "health_beauty": ("Health & beauty", "makeup, skincare, cosmetics, hair, vitamins"),
    "home_appliances": ("Home appliances", "iron, vacuum, blender, microwave"),
    "home_appliances_2": ("Large home appliances", "washing machine, fridge, stove, dishwasher"),
    "home_comfort_2": ("Home comfort accessories", "curtains, cushion covers, home textile"),
    "home_confort": ("Home comfort", "pillows, cushions, comfort, home textile"),
    "home_construction": ("Home building materials", "tiles, paint, plumbing, renovation"),
    "housewares": ("Housewares & kitchenware", "kitchen, cookware, utensils, storage, cleaning"),
    "industry_commerce_and_business": ("Business & industrial supplies", "packaging, shop equipment, industrial"),
    "kitchen_dining_laundry_garden_furniture": ("Kitchen, dining & garden furniture", "dining table, chairs, laundry, patio"),
    "la_cuisine": ("Kitchen & cooking", "cooking, chef, pots, pans"),
    "luggage_accessories": ("Luggage & travel", "suitcase, backpack, travel bag"),
    "market_place": ("General marketplace items", "general, mixed, various"),
    "music": ("Music", "music, songs, audio media"),
    "musical_instruments": ("Musical instruments", "guitar, piano, drum, keyboard instrument"),
    "office_furniture": ("Office furniture", "office chair, desk, filing cabinet"),
    "party_supplies": ("Party supplies", "balloons, party, birthday, decorations"),
    "perfumery": ("Perfume & fragrance", "perfume, fragrance, cologne, oud"),
    "pet_shop": ("Pet supplies", "dog, cat, pet food, aquarium"),
    "security_and_services": ("Security services", "security, alarm, service"),
    "signaling_and_security": ("Signs & security equipment", "cctv, alarm, signs, lock"),
    "small_appliances": ("Small appliances", "kettle, toaster, hair dryer, mixer"),
    "small_appliances_home_oven_and_coffee": ("Ovens & coffee machines", "oven, coffee machine, espresso"),
    "sports_leisure": ("Sports & leisure", "fitness, gym, bicycle, camping, football"),
    "stationery": ("Stationery & school supplies", "pen, notebook, school, office supplies"),
    "tablets_printing_image": ("Tablets, printers & imaging", "tablet, ipad, printer, ink"),
    "telephony": ("Mobile phones & accessories", "phone, smartphone, phone case, charger"),
    "toys": ("Toys", "toy, doll, lego, puzzle, kids"),
    "watches_gifts": ("Watches & gifts", "watch, smartwatch, gift, jewellery"),
    "unknown": ("Other / not sure", "other, not sure, unknown"),
}


def name(raw: str) -> str:
    """Display name for a category code."""
    if raw in CATEGORIES:
        return CATEGORIES[raw][0]
    return str(raw).replace("_", " ").capitalize()


def option_label(raw: str) -> str:
    """Name plus example products, so typing a product word finds its category."""
    if raw in CATEGORIES:
        display, words = CATEGORIES[raw]
        return f"{display}  ·  {words}"
    return name(raw)


def ordered(codes: list[str]) -> list[str]:
    """Categories sorted by display name, with 'Other / not sure' last."""
    return sorted(codes, key=lambda c: (c == "unknown", name(c).lower()))

