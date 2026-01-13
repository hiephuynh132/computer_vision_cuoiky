import wget

url = "https://scontent.fsgn13-1.fna.fbcdn.net/m1/v/t6/An-fxZJgr0X0iIWhTjt-LD_MqBxf0SVGno1ggNYwEkB9zq6nMuQaysGo2nO_T5hvoRX_gDkTEBqSD7GuyGY.zip?_nc_gid=TDe-MH1QW_VDzqTFnFultQ&_nc_oc=AdkJolfthNy_c5iE-vCSU7mjsgsYvsoA-FC_YW8X5e8ef7-qnGErQzpfgjgcxQJeiRw&ccb=10-5&oh=00_Afry1xO88-3nbPSzW7Tc9IicjjNUNTLY2GEAh3l7F86tAg&oe=6984B86F&_nc_sid=ba4296"
output = "meta_data.zip"

wget.download(url, out=output)
