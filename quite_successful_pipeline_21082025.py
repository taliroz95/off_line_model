


def lookup_price(products, product_name):
    price = products.get(product_name)

    if price == None:
        print("Product not found")
    else:
        print(product_name, price)



